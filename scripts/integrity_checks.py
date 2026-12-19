"""Integrity checks on the FINAL frozen models (plan Sec. 9.1 / 9.4 / 10):
1. leakage: EVERY unavailable SWIR value (hidden references, cloud-invalid pixels, Aqua dead-detector fill and, in
   modis_aquax mode, the Terra b6 reference placed at dead pixels) replaced by noise -> predictions at T, local
   evidence, re-mask features, texture, TTA spread and every head's scale are bit-identical;
2. projection audit: available SWIR values unchanged (max |xhat - x| over available entries == 0);
(NDVI from B8A/red is unchanged by construction: the model only writes SWIR; not a measured check.)
"""
import argparse, json, os
import numpy as np
import torch

from evirest.data.dataset import ChipStore, MaskedChips, get_stats, fetch_x
from evirest.data import gaps
from evirest.pipeline import load_point, frozen_step
from evirest.models.scale import ScaleHead, assemble, parse_variant, VARIANTS
from evirest.models.reconstructor import build_masks
from evirest.config import SWIR, NIR, RED
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--point", default="plong_s0")
    ap.add_argument("--heads", default="fh_main")
    ap.add_argument("--variants", default="feat,evid,evid_rm,evid@g5")
    ap.add_argument("--rank", type=int, default=5)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--split", default="test")
    ap.add_argument("--spec", default="primary")
    ap.add_argument("--real_mask", default=None)
    ap.add_argument("--tag", default="primary")
    a = ap.parse_args()
    from evirest.models.scale import TTA_VARIANTS
    from evirest.config import SENSOR
    dev = torch.device("cuda")
    mean_np, std_np = get_stats()
    mean, std = torch.tensor(mean_np, device=dev), torch.tensor(std_np, device=dev)
    m = load_point(a.point, dev)
    heads = {}
    for v in a.variants.split(","):
        src = [r for r in a.heads.split(",") if os.path.exists(os.path.join(ROOT, "runs", r, f"head_{v}.pt"))][0]
        ck = torch.load(os.path.join(ROOT, "runs", src, f"head_{v}.pt"), map_location="cpu", weights_only=False)
        h = ScaleHead(ck["cin"], 0.005 * std_np[SWIR], **ck.get("arch", {})); h.load_state_dict(ck["state"]); heads[v] = h.to(dev).eval()
    specs = sorted({parse_variant(v)[1] for v in heads if parse_variant(v)[1] is not None})
    need_tta = any(parse_variant(v)[0] in TTA_VARIANTS for v in heads)
    st = ChipStore([a.split])
    idx = np.arange(len(st)) if a.real_mask is None else np.where(st.has_real)[0]
    idx = np.random.default_rng(0).permutation(idx)[:a.n]
    ds = MaskedChips(st, gaps.SPECS[a.spec], seed_base=40_000_000, with_geom=True, index=idx, real_mask=a.real_mask)
    res = dict(sensor=SENSOR, split=a.split, spec=a.spec, real_mask=a.real_mask, point=a.point, heads=a.heads,
               variants=a.variants, n_chips=int(len(idx)), max_diff_pred=0.0, max_diff_evid=0.0, max_diff_remask=0.0,
               max_diff_tex=0.0, max_diff_tta=0.0, max_diff_scale=0.0, max_abs_change_available=0.0, n_hidden=0,
               n_perturbed=0)
    for b in torch.utils.data.DataLoader(ds, batch_size=16, num_workers=4):
        outs = []
        for noisy in (False, True):
            bb = dict(b)
            x = fetch_x(dict(b), st, dev).clone()
            if noisy:  # every SWIR value that is not an available input
                M_, _ = build_masks(b["v"].to(dev), b["d"].to(dev), b["vb"].to(dev) if "vb" in b else None)
                U = ~M_[:, SWIR]
                xs = x[:, SWIR]
                xs[U] = torch.randn(int(U.sum()), device=dev) * 0.3 + 5.0
                x[:, SWIR] = xs
                res["n_perturbed"] += int(U.sum())
            bb["x"] = x
            o = frozen_step(bb, st, [m], mean, std, dev, a.rank, need_evid=True, need_remask=True, evid_specs=specs,
                            need_tta=need_tta)
            o["scales"] = {}
            for v, h in heads.items():
                bv, sp = parse_variant(v)
                ev = o["evid_sets"][sp] if sp is not None else o["evid"]
                o["scales"][v] = h(assemble(bv, o["h"], o["geom"], ev, None, o.get("remask"), o.get("tex"), o.get("tta_std")))
            outs.append((o, x))
        (o0, x0), (o1, _) = outs
        T = o0["T"]
        res["n_hidden"] += int(T.sum())
        res["max_diff_pred"] = max(res["max_diff_pred"], float((o0["xhat"] - o1["xhat"])[T].abs().max()))
        res["max_diff_evid"] = max(res["max_diff_evid"], float((o0["evid"] - o1["evid"]).abs().max()))
        res["max_diff_remask"] = max(res["max_diff_remask"], float((o0["remask"] - o1["remask"]).abs().max()))
        res["max_diff_tex"] = max(res["max_diff_tex"], float((o0["tex"] - o1["tex"]).abs().max()))
        if need_tta:
            res["max_diff_tta"] = max(res["max_diff_tta"], float((o0["tta_std"] - o1["tta_std"]).abs().max()))
        for v in heads:
            res["max_diff_scale"] = max(res["max_diff_scale"], float((o0["scales"][v] - o1["scales"][v]).abs().max()))
        # projection audit on the clean run (full chip)
        v_, d_ = b["v"].to(dev), b["d"].to(dev)
        M, _ = build_masks(v_, d_, b["vb"].to(dev) if "vb" in b else None)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xhat, _ = m(x0, M)
        avail = M[:, SWIR]
        res["max_abs_change_available"] = max(res["max_abs_change_available"],
                                              float((xhat.float() - x0[:, SWIR])[avail].abs().max()))
    print(json.dumps(res, indent=1))
    ok = all(res[k] == 0.0 for k in ("max_diff_pred", "max_diff_evid", "max_diff_remask", "max_diff_tex",
                                     "max_diff_tta", "max_diff_scale", "max_abs_change_available"))
    res["PASS"] = bool(ok)
    json.dump(res, open(os.path.join(ROOT, "runs", a.heads.split(",")[0], f"integrity_{SENSOR}_{a.tag}.json"), "w"), indent=1)
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
