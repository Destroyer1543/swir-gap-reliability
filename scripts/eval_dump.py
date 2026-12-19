"""Run frozen point model(s), scale heads, and cheap baselines on a split with fixed masks.

Writes runs/<out>/dump_<tag>.npz with one record per hidden SWIR entry in the central
128x128 region (T=1), plus per-(chip,rep) region summaries for downstream index analysis.
"""
import argparse, json, os, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from evirest.data.dataset import ChipStore, MaskedChips, get_stats
from evirest.data import gaps
from evirest.models.scale import ScaleHead, VARIANTS, assemble, parse_variant, TTA_VARIANTS
from evirest.pipeline import load_point, frozen_step
from evirest.baselines.classical import linear_interp, harmonic
from evirest.evidence.geometry import GEOM_NAMES
from evirest.config import SWIR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED_BASE = dict(dev=20_000_000, cal=30_000_000, test=40_000_000, geo=50_000_000, uncfit=60_000_000)
SPECS = gaps.SPECS
DEN_MIN = 0.05  # index eligibility: NIR + SWIR >= 0.05 (reference and prediction)
THRESH = [-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]  # index exceedance operating points (region summaries)


def nd(n, s):
    return (n - s) / (n + s)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--point", required=True)
    ap.add_argument("--ens", default="")
    ap.add_argument("--heads", default="", help="scale-head run name(s), comma-separated; first match wins")
    ap.add_argument("--variants", default="")
    ap.add_argument("--split", required=True)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--spec", default="primary")
    ap.add_argument("--family", default=None)
    ap.add_argument("--bandset", default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--rank", type=int, default=3)
    ap.add_argument("--harmonic_iters", type=int, default=1500)
    ap.add_argument("--drop_bands", default="", help="evidence removal: comma list of guidance band indices made unavailable")
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--shuffle_evid", action="store_true",
                    help="control: permute evidence maps across batch items with identical mask geometry spec")
    ap.add_argument("--evid_mode", default="local", help="local | global (training-global statistics ablation)")
    ap.add_argument("--max_chips", type=int, default=0, help="quick checks: first N chips only")
    ap.add_argument("--real_mask", default=None, help="L7: swir | allband (real SLC-off gap geometry)")
    ap.add_argument("--terra_pseudo", action="store_true",
                    help="MODIS transport simulation on intact Terra b6 (SENSOR=modis): the chip's own Aqua dead-detector "
                         "pattern D is made unavailable (not a target) and a donor's pattern Q is placed on the rest "
                         "(targets Q & ~D, availability ~(D | Q)) -- the pseudo-dead construction of the genuine Aqua "
                         "product, but with every target observable. Pair with --real_mask swir1 dumps (targets = D).")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    tag = a.tag or f"{a.split}_{a.spec}"
    out = os.path.join(ROOT, "runs", a.out)
    os.makedirs(out, exist_ok=True)
    dev = torch.device("cuda")
    mean_np, std_np = get_stats()
    mean, std = torch.tensor(mean_np, device=dev), torch.tensor(std_np, device=dev)
    models = [load_point(a.point, dev)] + [load_point(n, dev) for n in a.ens.split(",") if n]
    heads, head_files = {}, []
    if a.heads:
        for v in a.variants.split(","):
            src = [r for r in a.heads.split(",") if os.path.exists(os.path.join(ROOT, "runs", r, f"head_{v}.pt"))][0]
            ck = torch.load(os.path.join(ROOT, "runs", src, f"head_{v}.pt"), map_location="cpu", weights_only=False)
            h = ScaleHead(ck["cin"], 0.005 * std_np[SWIR], **ck.get("arch", {}))
            h.load_state_dict(ck["state"])
            heads[v] = h.to(dev).eval()
            head_files.append(os.path.join(ROOT, "runs", src, f"head_{v}.pt"))
    store = ChipStore([a.split])
    if a.terra_pseudo:
        from evirest.config import SENSOR
        assert SENSOR == "modis" and not a.real_mask, "--terra_pseudo: Terra (SENSOR=modis), no --real_mask"
        store.VB = ~np.asarray(store.P)  # own dead pattern unavailable on b6, as in the genuine Aqua product
    mk = {k: v for k, v in dict(family=a.family, bandset=a.bandset, width=a.width).items() if v is not None}
    index = None
    if a.real_mask or a.terra_pseudo:
        index = np.where(store.has_real)[0]
    if a.max_chips:
        index = (np.arange(len(store)) if index is None else index)[:a.max_chips]
    ds = MaskedChips(store, SPECS[a.spec], seed_base=SEED_BASE[a.split] + a.seed_offset, reps=a.reps,
                     with_geom=True, mask_kw=mk, real_mask=a.real_mask, index=index)
    if a.terra_pseudo:
        ds.real_mask = "pseudo"  # set after construction: MaskedChips asserts pseudo only for the Aqua product
    dl = DataLoader(ds, batch_size=32, num_workers=a.workers)
    drop = [int(x) for x in a.drop_bands.split(",") if x]
    rec = {k: [] for k in ["chip", "rep", "band", "r", "c", "x", "xhat", "local", "ridge", "lin", "harm",
                           "nir", "scl", "family", "width", "bandset", "log_dist", "fail", "ens_mean", "ens_std",
                           "ev_audit_med", "ev_sdist", "ev_dis", "ev_var", "ev_renergy", "guide",
                           "ev_rm33", "ev_rm65", "ev_rm129", "ev_rm_fail65"]
           + [f"s_{v}" for v in heads]}
    summ = {k: [] for k in ["chip", "rep", "n_valid", "n_hidden_b11", "n_hidden_b12", "S_obs_g1", "n_obs_g1",
                            "S_obs_g2", "n_obs_g2", "S_all_g1", "S_all_g2", "n_elig_g1", "n_elig_g2",
                            "C_obs_g1", "C_obs_g2", "C_all_g1", "C_all_g2"]}
    fam_code = {"isolated": 0, "stripes": 1, "bursts": 2, "block2d": 3, "wholeband": 4, "slc": 5, "pseudo": 6}
    bs_code = {"b11": 0, "b12": 1, "same": 2, "displaced": 3}
    scl_np = store.S
    t0 = time.time()
    for bi_, b in enumerate(dl):
        o = frozen_step(b, store, models, mean, std, dev, a.rank, need_evid=True, drop_bands=drop, evid_mode=a.evid_mode,
                        need_remask=any(VARIANTS[parse_variant(v)[0]][4] for v in heads),
                        evid_specs=sorted({parse_variant(v)[1] for v in heads if parse_variant(v)[1] is not None}),
                        need_tta=any(parse_variant(v)[0] in TTA_VARIANTS for v in heads))
        if a.shuffle_evid:
            g = torch.Generator().manual_seed(bi_)
            keys = [f"{f}|{w}|{s_}" for f, w, s_ in zip(b["family"], b["width"].tolist(), b["bandset"])]
            perm = torch.arange(len(keys))
            for key in set(keys):
                ii = torch.tensor([j for j, k_ in enumerate(keys) if k_ == key])
                perm[ii] = ii[torch.randperm(len(ii), generator=g)]
            o["evid"] = o["evid"][perm.to(dev)]
        T = o["T"]
        x, xhat = o["x"], o["xhat"]
        scales = {}
        for v, h in heads.items():
            bv, sp = parse_variant(v)
            ev = o["evid_sets"][sp] if sp is not None else o.get("evid")
            scales[v] = h(assemble(bv, o["h"], o["geom"], ev, o.get("ens_std"), o.get("remask"), o.get("tex"), o.get("tta_std")))
        # cheap classical baselines on the full chip, cropped
        xcpu = b["x"].cpu()
        xs = xcpu[:, SWIR].numpy()
        av = (b["v"][:, None] & b["d"]).numpy()
        lin = linear_interp(xs, av)
        harm = harmonic(b["x"][:, SWIR], torch.from_numpy(av).to(dev), iters=a.harmonic_iters,
                        init=torch.from_numpy(lin).float().to(dev))
        lin = torch.from_numpy(lin[..., 64:192, 64:192]).float().to(dev)
        harm = harm[..., 64:192, 64:192]
        idx = b["idx"].numpy()
        reps = b["rep"].numpy()
        nz = T.nonzero(as_tuple=True)  # (i, band, r, c)
        i_, b_, r_, c_ = nz
        rec["chip"].append(idx[i_.cpu().numpy()])
        rec["rep"].append(reps[i_.cpu().numpy()].astype(np.int8))
        rec["band"].append(b_.cpu().numpy().astype(np.int8))
        rec["r"].append(r_.cpu().numpy().astype(np.uint8))
        rec["c"].append(c_.cpu().numpy().astype(np.uint8))
        for k, t in [("x", x), ("xhat", xhat), ("local", o["local"]), ("ridge", o["ridge"]), ("lin", lin),
                     ("harm", harm)]:
            rec[k].append(t[nz].float().cpu().numpy())
        rec["nir"].append(o["nir"][i_, r_, c_].float().cpu().numpy())
        xg = xcpu[:, :SWIR[0]]  # guidance bands, full chip
        rec["guide"].append(xg[i_.cpu(), :, (r_ + 64).cpu(), (c_ + 64).cpu()].numpy().astype(np.float16))
        ii = i_.cpu().numpy()
        rec["scl"].append(scl_np[idx[ii], r_.cpu().numpy() + 64, c_.cpu().numpy() + 64])
        rec["family"].append(np.array([fam_code[f] for f in b["family"]], np.int8)[ii])
        rec["bandset"].append(np.array([bs_code[f] for f in b["bandset"]], np.int8)[ii])
        rec["width"].append(b["width"].numpy().astype(np.int16)[ii])
        rec["log_dist"].append(o["geom"][:, :, GEOM_NAMES.index("log_dist")][nz].cpu().numpy())
        from evirest.evidence.local import FEATURE_NAMES as _FN
        rec["fail"].append(o["evid"][:, :, _FN.index("fail")][nz].cpu().numpy().astype(np.int8))  # per band, incl. no-observed-band
        from evirest.evidence.local import FEATURE_NAMES as FN
        for key, fname in [("ev_audit_med", "log_audit_med"), ("ev_sdist", "support_dist"), ("ev_dis", "disagree"),
                           ("ev_var", "log_var_model"), ("ev_renergy", "log_resid_energy")]:
            rec[key].append(o["evid"][:, :, FN.index(fname)][nz].cpu().numpy())
        if "remask" in o:  # raw re-mask audit (log mean abs error of the re-run predictor per window; fail flag)
            from evirest.evidence.remask import REMASK_NAMES as RN
            for key, fname in [("ev_rm33", "log_rm_mae33"), ("ev_rm65", "log_rm_mae65"), ("ev_rm129", "log_rm_mae129"),
                               ("ev_rm_fail65", "rm_fail65")]:
                rec[key].append(o["remask"][:, :, RN.index(fname)][nz].float().cpu().numpy())
        if "ens_std" in o:
            rec["ens_mean"].append(o["ens_mean"][nz].cpu().numpy())
            rec["ens_std"].append(o["ens_std"][nz].cpu().numpy())
        for v in heads:
            rec[f"s_{v}"].append(scales[v][nz].float().cpu().numpy())
        # region summaries (valid pixels of the central region)
        vr = b["v"][:, 64:192, 64:192].to(dev)
        nir = o["nir"]
        for k in range(len(idx)):
            summ["chip"].append(idx[k]); summ["rep"].append(reps[k])
            summ["n_valid"].append(int(vr[k].sum()))
            summ["n_hidden_b11"].append(int(T[k, 0].sum())); summ["n_hidden_b12"].append(int(T[k, 1].sum()))
            for g, bb in (("g1", 0), ("g2", 1)):
                s_ref = x[k, bb]
                den = nir[k] + s_ref
                elig = vr[k] & (den >= DEN_MIN)
                obs = elig & ~T[k, bb]
                gi = nd(nir[k], s_ref)
                summ[f"S_obs_{g}"].append(float(gi[obs].sum())); summ[f"n_obs_{g}"].append(int(obs.sum()))
                summ[f"S_all_{g}"].append(float(gi[elig].sum())); summ[f"n_elig_{g}"].append(int(elig.sum()))
                th = torch.tensor(THRESH, device=dev).view(-1, 1)
                summ[f"C_obs_{g}"].append((gi[obs][None] > th).sum(1).cpu().numpy())
                summ[f"C_all_{g}"].append((gi[elig][None] > th).sum(1).cpu().numpy())
        if bi_ % 20 == 0:
            print(f"batch {bi_}/{len(dl)} {time.time() - t0:.0f}s", flush=True)
    res = {k: np.concatenate(v) for k, v in rec.items() if v}
    res.update({f"summ_{k}": np.asarray(v) for k, v in summ.items()})
    from evirest.provenance import record
    pts = [a.point] + [n for n in a.ens.split(",") if n]
    ver = record(out, tag, __file__, vars(a), [os.path.join(ROOT, "runs", n, "best.pt") for n in pts] + head_files)
    meta = dict(args=vars(a), chips=store.df.to_dict("list"), code_version=ver)
    np.savez(os.path.join(out, f"dump_{tag}.npz"), meta=json.dumps(meta), **res)
    print("saved", tag, "entries", len(res["x"]), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
