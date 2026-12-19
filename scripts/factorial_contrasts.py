"""Paired spatial-cluster summaries of the training × calibration factorial (RESEARCH.md §1.4k K1, descriptive).

Regimes as in §1.4j J1 (heads P/B × calibration P/B, predictor plong_s0). For each head: cluster-equal pixel-90 coverage per
test cluster, mean over 50 calibration draws (cluster units, seeds of raw_gbm.calibrate); contrasts between regimes with a paired
test-cluster bootstrap (2,000 draws) and, separately, the 5-95% spread of the contrast over calibration draws.
usage: factorial_contrasts.py TEST_TAG   (writes runs/ev3_tc_b/factorial_<test>.json)
"""
import json, os, sys
import numpy as np
from evirest.evaluation.metrics import load_dump, conformal_q
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json

ROOT = "/root/sate"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from raw_gbm import prep, ALPHA, DRAWS  # noqa: E402
HEADS = ("feat", "feat_tta", "evid", "feat_rm", "evid_rm")
KEYS = ("chip", "rep", "band", "r", "c")


def per_cluster(c, t, h):
    corder = np.argsort(c["group"], kind="stable")
    gcount = np.bincount(c["group"], minlength=c["G"])
    cstart = np.r_[0, np.cumsum(gcount)[:-1]]
    cg = np.where(gcount > 0)[0]
    by_cl = {k: cg[c["clab"][cg] == k] for k in np.unique(c["clab"][cg])}
    tg = np.bincount(t["group"], minlength=t["G"])
    okg = tg > 0
    tcl = t["clab"][np.flatnonzero(okg)]
    ncl = np.bincount(tcl)
    keep = ncl > 0
    cr, s = c["err"] / c[f"s_{h}"], t[f"s_{h}"].astype(np.float64)
    rows = []
    for r in range(DRAWS):
        rng = np.random.default_rng(1000 + r)
        gsel = np.array([by_cl[k][rng.integers(len(by_cl[k]))] for k in by_cl])
        pick = corder[cstart[gsel] + (rng.random(len(gsel)) * gcount[gsel]).astype(int)]
        q = conformal_q(cr[pick], ALPHA)
        gcov = np.bincount(t["group"], weights=t["err"] <= q * s, minlength=t["G"])[okg] / tg[okg]
        rows.append(np.bincount(tcl, weights=gcov)[keep] / ncl[keep])
    return np.stack(rows)  # draws x clusters


def contrast(a, b, W):
    d = a.mean(0) - b.mean(0)
    bs = (W @ d) / W.sum(1)
    dr = (a - b).mean(1)
    return dict(est=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                draw_p05=float(np.percentile(dr, 5)), draw_p95=float(np.percentile(dr, 95)))


def main():
    tag = sys.argv[1]
    P = {k: prep(load_dump(f"{ROOT}/runs/ev3_tc_p/dump_{k}.npz")) for k in ("cal_primary", "cal_broad", tag)}
    B = {k: prep(load_dump(f"{ROOT}/runs/ev3_tc_b/dump_{k}.npz")) for k in ("cal_primary", "cal_broad", tag)}
    for k in KEYS:
        assert np.array_equal(P[tag][k], B[tag][k]), f"{tag}: entries differ in {k}"
        assert np.array_equal(P["cal_broad"][k], B["cal_broad"][k]), f"cal_broad: entries differ in {k}"
        assert np.array_equal(P["cal_primary"][k], B["cal_primary"][k]), f"cal_primary: entries differ in {k}"
    M = {}
    for h in HEADS:
        M[h] = dict(pp=per_cluster(P["cal_primary"], P[tag], h), pb=per_cluster(P["cal_broad"], P[tag], h),
                    bp=per_cluster(B["cal_primary"], B[tag], h), bb=per_cluster(B["cal_broad"], B[tag], h))
    C = M["feat"]["pp"].shape[1]
    rng = np.random.default_rng(11)
    W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(2000)]).astype(float)
    res = dict(test=tag, n_test_clusters=int(C), heads={})
    for h, m in M.items():
        res["heads"][h] = dict(level={k: float(v.mean()) for k, v in m.items()},
                               broad_cal_minus_base=contrast(m["pb"], m["pp"], W), broad_heads_minus_base=contrast(m["bp"], m["pp"], W),
                               both_minus_base=contrast(m["bb"], m["pp"], W),
                               remask_base_minus_broad_heads=contrast(M["evid_rm"]["pp"], m["bp"], W))
    json.dump(res, open(f"{ROOT}/runs/ev3_tc_b/factorial_{tag}.json", "w"), indent=1)
    print(tag, {h: {k: round(v, 3) for k, v in r["level"].items()} for h, r in res["heads"].items()}, flush=True)


if __name__ == "__main__":
    main()
