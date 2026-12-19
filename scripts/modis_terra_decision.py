"""Application example with an independent reference (review round 5, RESEARCH.md §1.4h R5-2).

At genuinely dead Aqua b6 pixels (dump *_aquadead: x = same-period Terra b6, xhat = reconstruction, nir = Aqua NIR), an
NDMI-type class decision g = ND(NIR, b6) > t made from the reconstruction is compared with the class from Terra b6.
Pixels are decided most-confident-first by the literal margin |g_hat - t| or by the standardized margin |g_hat - t| /
sigma_g (sigma_g = 2 NIR / (NIR + b6_hat)^2 * s_head, first order). Eligibility is prediction-only (NIR + b6_hat >= 0.05).
Reported per threshold: disagreement with Terra among the 50/80/90/100% most confident entries, whole-tile bootstrap
intervals for the contrasts, and the Aqua-vs-Terra class disagreement on WORKING detectors (observed Aqua b6), the noise
floor of Terra as a reference (Terra differs in compositing day and view geometry).
usage: modis_terra_decision.py RUN SPLIT   (writes runs/RUN/terra_decision_SPLIT.json)
"""
import json, os, sys
import numpy as np
from evirest.evaluation.metrics import load_dump
from evirest.config import BANDS
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json

ROOT, RAW = "/root/sate", "/root/sate/data/raw_modis"
NIR, B6 = BANDS.index("b02"), BANDS.index("b06")  # raw MODIS band order follows config.BANDS (b03, b04, b01, b05, b02, b06, b07)
THRESH, FRACS, HEADS, DEN_MIN, K, NBOOT = (0.0, 0.1, 0.2, 0.3), (0.5, 0.8, 0.9, 1.0), ("const", "feat", "feat_tta", "evid_rm"), 0.05, 2000, 1000


def nd(a, b):
    return (a - b) / (a + b)


def binned(conf, wrong, tile, nT):
    """Most-confident-first order -> K equal-count bins; per (bin, tile) counts of entries and of wrong decisions."""
    o = np.argsort(-conf, kind="stable")
    kb = (np.arange(len(o)) * K) // len(o)
    key = kb * nT + tile[o]
    N = np.bincount(key, minlength=K * nT).reshape(K, nT).astype(float)
    W = np.bincount(key, weights=wrong[o].astype(float), minlength=K * nT).reshape(K, nT)
    return N, W


def rate_at(NW, w, frac):
    """Disagreement among the `frac` most confident entries under tile weights w (interpolated in the crossing bin)."""
    N, W = NW
    n, e = N @ w, W @ w
    cn, ce = np.cumsum(n), np.cumsum(e)
    T = frac * cn[-1]
    k = min(int(np.searchsorted(cn, T)), len(cn) - 1)
    pn, pe = (cn[k - 1], ce[k - 1]) if k > 0 else (0.0, 0.0)
    f = (T - pn) / n[k] if n[k] > 0 else 0.0
    return (pe + f * e[k]) / T


def main():
    run, split = sys.argv[1], sys.argv[2]
    d = load_dump(f"{ROOT}/runs/{run}/dump_{split}_aquadead.npz")
    ch = d["_chips"]
    tiles, tile_of_chip = np.unique(ch.tile.values, return_inverse=True)
    nT = len(tiles)
    nir, xh, ref = d["nir"].astype(np.float64), d["xhat"].astype(np.float64), d["x"].astype(np.float64)
    elig = (nir + xh) >= DEN_MIN
    nir, xh, ref = nir[elig], xh[elig], ref[elig]
    tile = tile_of_chip[d["chip"][elig]]
    g_hat = nd(nir, xh)
    with np.errstate(divide="ignore", invalid="ignore"):
        g_ref = nd(nir, ref)
    dgds = 2 * nir / (nir + xh) ** 2
    out = dict(run=run, split=split, n_eligible=int(elig.sum()), n_hidden=int(len(elig)), n_tiles=int(nT), thresholds={})
    rng = np.random.default_rng(5)
    W_boot = [np.bincount(rng.integers(0, nT, nT), minlength=nT).astype(float) for _ in range(NBOOT)]
    for t in THRESH:
        wrong = (g_hat > t) != (g_ref > t)
        conf = {"margin": np.abs(g_hat - t)}
        for h in HEADS:
            conf[h] = np.abs(g_hat - t) / (dgds * d[f"s_{h}"][elig].astype(np.float64))
        pre = {m: binned(c, wrong, tile, nT) for m, c in conf.items()}
        w0 = np.ones(nT)
        r = dict(base_disagreement=float(wrong.mean()), at={})
        for f in FRACS:
            r["at"][str(f)] = {m: float(rate_at(pre[m], w0, f)) for m in pre}
        for f in (0.8, 0.9):
            for a, b in (("evid_rm", "margin"), ("evid_rm", "feat"), ("evid_rm", "feat_tta"), ("feat", "margin")):
                est = rate_at(pre[b], w0, f) - rate_at(pre[a], w0, f)  # > 0: `a` disagrees less with Terra
                bs = [rate_at(pre[b], w, f) - rate_at(pre[a], w, f) for w in W_boot]
                r[f"{a}_fewer_than_{b}@{f}"] = dict(est=float(est), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
        out["thresholds"][str(t)] = r
        print(t, round(r["base_disagreement"], 4), {k: round(v, 4) for k, v in r["at"]["0.9"].items()},
              r["evid_rm_fewer_than_margin@0.9"], flush=True)
    # noise floor: observed Aqua b6 vs Terra b6 classes on WORKING detectors of the same chips (same NIR)
    fl = {str(t): dict(n=0, wrong=0) for t in THRESH}
    for f in ch.file.values:
        z = np.load(os.path.join(RAW, f))
        A, Tt = z["aqua"].astype(np.float64) * 1e-4, z["terra"].astype(np.float64) * 1e-4
        sl = (slice(64, 192), slice(64, 192))
        work = z["valid_aqua"][sl] & z["valid_terra"][sl] & ~z["aqua_b6_fill"][sl]
        n2, a6, t6 = A[NIR][sl][work], A[B6][sl][work], Tt[B6][sl][work]
        ok = (n2 + a6) >= DEN_MIN
        ga, gt = nd(n2[ok], a6[ok]), nd(n2[ok], t6[ok])
        for t in THRESH:
            fl[str(t)]["n"] += int(ok.sum())
            fl[str(t)]["wrong"] += int(((ga > t) != (gt > t)).sum())
    out["working_detector_floor"] = {t: dict(n=v["n"], disagreement=v["wrong"] / max(v["n"], 1)) for t, v in fl.items()}
    print("floor", {t: round(v["disagreement"], 4) for t, v in out["working_detector_floor"].items()})
    fn = f"{ROOT}/runs/{run}/terra_decision_{split}.json"
    json.dump(out, open(fn, "w"), indent=1)
    print("wrote", fn)


if __name__ == "__main__":
    main()
