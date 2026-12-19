"""Exact check of the Terra decision contrast (RESEARCH.md §1.4j J6): the primary contrast of modis_terra_decision.py (t = 0.1,
90% decided, evid_rm vs literal margin; also feat vs margin) computed without binning, with an exact whole-tile bootstrap, and
binned at K = 2,000 and 4,000 on the same tile draws.
usage: terra_exact.py RUN SPLIT   (writes runs/RUN/terra_exact_SPLIT.json)
"""
import json, os, sys
import numpy as np
from evirest.evaluation.metrics import load_dump
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json

ROOT = "/root/sate"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import modis_terra_decision as mtd  # noqa: E402
T, F, NB = 0.1, 0.9, 500


def exact_rate(o_tile, o_wrong, w, f):
    wt = w[o_tile]
    cn, ce = np.cumsum(wt), np.cumsum(wt * o_wrong)
    tgt = f * cn[-1]
    k = int(np.searchsorted(cn, tgt))
    pn, pe = (cn[k - 1], ce[k - 1]) if k > 0 else (0.0, 0.0)
    fr = (tgt - pn) / wt[k] if wt[k] > 0 else 0.0
    return (pe + fr * (ce[k] - pe)) / tgt


def main():
    run, split = sys.argv[1], sys.argv[2]
    d = load_dump(f"{ROOT}/runs/{run}/dump_{split}_aquadead.npz")
    ch = d["_chips"]
    tiles, toc = np.unique(ch.tile.values, return_inverse=True)
    nT = len(tiles)
    nir, xh, ref = d["nir"].astype(np.float64), d["xhat"].astype(np.float64), d["x"].astype(np.float64)
    elig = (nir + xh) >= mtd.DEN_MIN
    nir, xh, ref = nir[elig], xh[elig], ref[elig]
    tile = toc[d["chip"][elig]]
    g_hat = mtd.nd(nir, xh)
    with np.errstate(divide="ignore", invalid="ignore"):
        g_ref = mtd.nd(nir, ref)
    dgds = 2 * nir / (nir + xh) ** 2
    wrong = (g_hat > T) != (g_ref > T)
    conf = {"margin": np.abs(g_hat - T)}
    for h in ("feat", "evid_rm"):
        conf[h] = np.abs(g_hat - T) / (dgds * d[f"s_{h}"][elig].astype(np.float64))
    order = {m: np.argsort(-c, kind="stable") for m, c in conf.items()}
    rng = np.random.default_rng(5)
    W = [np.bincount(rng.integers(0, nT, nT), minlength=nT).astype(float) for _ in range(NB)]
    w0 = np.ones(nT)
    ex = {m: (tile[o], wrong[o].astype(float)) for m, o in order.items()}
    res = dict(run=run, split=split, n=int(len(wrong)), t=T, f=F, n_boot=NB, exact={}, binned={})
    for a in ("evid_rm", "feat"):
        est = exact_rate(*ex["margin"], w0, F) - exact_rate(*ex[a], w0, F)
        bs = [exact_rate(*ex["margin"], w, F) - exact_rate(*ex[a], w, F) for w in W]
        res["exact"][f"{a}_fewer_than_margin"] = dict(est=float(est), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    for K in (2000, 4000):
        mtd.K = K
        pre = {m: mtd.binned(c, wrong, tile, nT) for m, c in conf.items()}
        for a in ("evid_rm", "feat"):
            est = mtd.rate_at(pre["margin"], w0, F) - mtd.rate_at(pre[a], w0, F)
            bs = [mtd.rate_at(pre["margin"], w, F) - mtd.rate_at(pre[a], w, F) for w in W]
            res["binned"][f"K{K}_{a}"] = dict(est=float(est), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    print(json.dumps(res, indent=1))
    json.dump(res, open(f"{ROOT}/runs/{run}/terra_exact_{split}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
