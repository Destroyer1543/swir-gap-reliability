"""Re-mask audit: representativeness of pseudo-gaps and sensitivity to the offset set (review item 5).

(a) Representativeness: for real hidden targets and for the pseudo-gaps the audit creates, the depth (distance to
    the nearest available same-band SWIR pixel) and the U-Net absolute error, binned by depth.
(b) Sensitivity: alternative offset sets (count 1/3/6, magnitude 8/16/32 px), and the default set with a
    zero-filled (non-wrapping) translation instead of torch.roll's circular one ('default_3x16_nowrap'; boundary
    check: with roll, a gap pattern shifted past one chip edge re-enters at the opposite edge). For each set: Spearman correlation
    of the raw audit feature (log_rm_mae65) with the true error, its standalone selective risk, and the trained
    evid_rm / feat_rm heads re-evaluated with that set's features (heads were trained with the default set).
usage: remask_study.py --spec primary|stress [--chips 640]
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy.stats import spearmanr
from scipy.ndimage import distance_transform_edt

from evirest.data.dataset import ChipStore, MaskedChips, get_stats
from evirest.data import gaps
from evirest.models.scale import ScaleHead, assemble
from evirest.pipeline import load_point, frozen_step
from evirest.evidence.remask import remask_audit, SHIFTS
from evirest.evaluation.metrics import risk_curve, RET, aurc
from evirest.config import SWIR
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = "/root/sate"
SETS = {
    "default_3x16": SHIFTS,
    "1x16": [(16, 16)],
    "6x16": SHIFTS + [(-24, 8), (8, 24), (-8, -24)],
    "3x8": [(8, 8), (-8, -8), (12, -4)],
    "3x32": [(32, 32), (-32, -32), (48, -16)],
}
DBINS = [1, 2, 3, 5, 9, 17, 33, 10 ** 6]
NOWRAP = {"default_3x16_nowrap": SHIFTS}


def shift_zero(T, dy, dx):
    """Translate [..., H, W] by (dy, dx) with zero fill (no wrap-around)."""
    out = torch.zeros_like(T)
    H, W = T.shape[-2:]
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[..., yd, xd] = T[..., ys, xs]
    return out


@torch.no_grad()
def remask_audit_nowrap(model, x, M, T, swir, shifts=SHIFTS, r0=64, r1=192):
    """evirest.evidence.remask.remask_audit with a zero-filled translation (analysis copy; identical otherwise)."""
    from evirest.evidence.remask import SCALES
    E = torch.zeros_like(T, dtype=torch.float32)
    C = torch.zeros_like(T, dtype=torch.float32)
    Msw = M[:, swir]
    for dy, dx in shifts:
        P = Msw & shift_zero(T, dy, dx)
        if not P.any():
            continue
        M2 = M.clone()
        M2[:, swir] = Msw & ~P
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, prop = model(x, M2)
        err = (prop.float() - x[:, swir]).abs()
        E += err * P
        C += P.float()
    feats, dens, fail = [], None, None
    for k in SCALES:
        e = F.avg_pool2d(E, k, 1, k // 2, count_include_pad=False)
        c = F.avg_pool2d(C, k, 1, k // 2, count_include_pad=False)
        ok = c * k * k >= 5
        feats.append(torch.where(ok, torch.log(e / c.clamp_min(1e-9) + 1e-4), torch.zeros_like(e)))
        if k == 65:
            dens, fail = c, (~ok).float()
    out = torch.stack(feats + [dens, fail], 2)
    return out[..., r0:r1, r0:r1]


def depth(avail):
    """distance (px) from every pixel to the nearest available pixel; avail [H,W] bool."""
    return distance_transform_edt(~avail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="primary")
    ap.add_argument("--chips", type=int, default=640)
    ap.add_argument("--point", default="plong_s0")
    ap.add_argument("--heads", default="fh_main")
    a = ap.parse_args()
    dev = torch.device("cuda")
    mean_np, std_np = get_stats()
    mean, std = torch.tensor(mean_np, device=dev), torch.tensor(std_np, device=dev)
    model = load_point(a.point, dev)
    heads = {}
    for v in ("feat", "feat_rm", "evid_rm"):
        src = [r for r in a.heads.split(",") if os.path.exists(f"{ROOT}/runs/{r}/head_{v}.pt")][0]  # first match
        ck = torch.load(f"{ROOT}/runs/{src}/head_{v}.pt", map_location="cpu", weights_only=False)
        h = ScaleHead(ck["cin"], 0.005 * std_np[SWIR], **ck.get("arch", {}))
        h.load_state_dict(ck["state"])
        heads[v] = h.to(dev).eval()
    st = ChipStore(["test"])
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(st), min(a.chips, len(st)), replace=False))
    ds = MaskedChips(st, gaps.SPECS[a.spec], seed_base=40_000_000, with_geom=True, index=idx)
    dl = DataLoader(ds, batch_size=16, num_workers=4)
    ALL = list(SETS) + list(NOWRAP)
    rec = {k: [] for k in ["err", "band", "chip", "s_feat"] + [f"s_evid_rm_{s}" for s in ALL] +
           [f"s_feat_rm_{s}" for s in ALL] + [f"raw_{s}" for s in ALL]}
    rep = {"true": {"depth": [], "err": []}, "pseudo": {"depth": [], "err": []}}
    with torch.no_grad():
        for bi, b in enumerate(dl):
            o = frozen_step(b, st, [model], mean, std, dev, rank=5, need_evid=True, need_remask=False)
            x = o["x"]
            T = o["T"]
            err = (o["xhat"] - x).abs()
            # full-chip tensors for re-running the audit
            from evirest.data.dataset import fetch_x
            from evirest.models.reconstructor import build_masks
            xf = fetch_x(b, st, dev)
            M, Tf = build_masks(b["v"].to(dev), b["d"].to(dev))
            sel = T
            rec["err"].append(err[sel].cpu().numpy())
            rec["band"].append(torch.arange(2, device=dev).view(1, 2, 1, 1).expand_as(T)[sel].cpu().numpy().astype(np.int8))
            rec["chip"].append((b["idx"].to(dev).view(-1, 1, 1, 1).expand_as(T))[sel].cpu().numpy())
            rec["s_feat"].append(heads["feat"](assemble("feat", o["h"], o["geom"], o["evid"], None, None))[sel].cpu().numpy())
            for sname, shifts in list(SETS.items()) + list(NOWRAP.items()):
                fn_ = remask_audit_nowrap if sname in NOWRAP else remask_audit
                rm = fn_(model, xf, M, Tf, SWIR, shifts=shifts)
                for v in ("feat_rm", "evid_rm"):
                    s = heads[v](assemble(v, o["h"], o["geom"], o["evid"], None, rm))
                    rec[f"s_{v}_{sname}"].append(s[sel].cpu().numpy())
                rec[f"raw_{sname}"].append(rm[:, :, 1][sel].cpu().numpy())  # log_rm_mae65 (0 where audit failed)
            # (a) representativeness, default offsets: depth + error of true targets vs pseudo-gaps
            Msw = M[:, SWIR]
            for dy, dx in SHIFTS:
                P = Msw & torch.roll(Tf, shifts=(dy, dx), dims=(-2, -1))
                M2 = M.clone()
                M2[:, SWIR] = Msw & ~P
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, prop = model(xf, M2)
                perr = (prop.float() - xf[:, SWIR]).abs()
                Pc, M2c = P.cpu().numpy(), M2[:, SWIR].cpu().numpy()
                pe = perr.cpu().numpy()
                for i in range(P.shape[0]):
                    for bnd in (0, 1):
                        reg = (slice(64, 192), slice(64, 192))
                        pm = Pc[i, bnd][reg]
                        if pm.any():
                            dmap = depth(M2c[i, bnd])[reg]
                            rep["pseudo"]["depth"].append(dmap[pm])
                            rep["pseudo"]["err"].append(pe[i, bnd][reg][pm])
            Tc, Mc = Tf.cpu().numpy(), Msw.cpu().numpy()
            te = (o["xhat"] - x).abs().cpu().numpy()
            for i in range(Tf.shape[0]):
                for bnd in (0, 1):
                    tm = Tc[i, bnd][64:192, 64:192]
                    if tm.any():
                        rep["true"]["depth"].append(depth(Mc[i, bnd])[64:192, 64:192][tm])
                        rep["true"]["err"].append(te[i, bnd][tm])
            if bi % 10 == 0:
                print("batch", bi, flush=True)
    R = {k: np.concatenate(v) for k, v in rec.items()}
    i80 = int(np.argmin(np.abs(RET - 0.8)))

    def m80(s):
        cs = [risk_curve(R["err"][R["band"] == bb], s[R["band"] == bb]) for bb in (0, 1)]
        c = np.mean(cs, 0)
        return float(c[i80]), aurc(c)
    out = dict(spec=a.spec, n_chips=int(len(idx)), n_entries=int(len(R["err"])), sets={k: [list(s) for s in v] for k, v in SETS.items()})
    f80, fau = m80(R["s_feat"])
    out["feat"] = dict(mae80=f80, aurc=fau)
    out["by_set"] = {}
    for sname in ALL:
        raw = R[f"raw_{sname}"]
        ok = raw != 0
        rho = spearmanr(raw[ok], R["err"][ok]).statistic if ok.sum() > 10 else float("nan")
        r80, rau = m80(np.where(ok, raw, np.median(raw[ok]) if ok.any() else 0))
        e80, eau = m80(R[f"s_evid_rm_{sname}"])
        fr80, frau = m80(R[f"s_feat_rm_{sname}"])
        out["by_set"][sname] = dict(audit_available=float(ok.mean()), spearman_raw=float(rho), raw_mae80=r80,
                                    evid_rm_mae80=e80, evid_rm_rel_vs_feat=(f80 - e80) / f80,
                                    feat_rm_mae80=fr80, feat_rm_rel_vs_feat=(f80 - fr80) / f80)
        print(sname, json.dumps(out["by_set"][sname]), flush=True)
    rr = {}
    for k in ("true", "pseudo"):
        dpt, er = np.concatenate(rep[k]["depth"]), np.concatenate(rep[k]["err"])
        bins = np.digitize(dpt, DBINS[1:-1], right=False)
        rr[k] = dict(n=int(len(dpt)), depth_mean=float(dpt.mean()), depth_p90=float(np.percentile(dpt, 90)),
                     share_by_depth=[float(np.mean(bins == j)) for j in range(len(DBINS) - 1)],
                     mae_by_depth=[float(er[bins == j].mean()) if (bins == j).any() else None for j in range(len(DBINS) - 1)],
                     mae=float(er.mean()))
    rr["depth_bins_px"] = [f"{DBINS[j]}-{DBINS[j + 1] - 1}" for j in range(len(DBINS) - 1)]
    out["representativeness"] = rr
    print(json.dumps(rr, indent=1))
    json.dump(out, open(f"{ROOT}/runs/{os.environ.get('EVIREST_MAIN_RUN', 'ev_main')}/remask_study_{a.spec}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
