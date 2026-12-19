"""Depth-stratified (Mondrian) split conformal calibration from the stored dumps (review request): one quantile per gap-depth
bin, calibration on PRIMARY masks with cluster units (hierarchical sampler of raw_gbm.calibrate, 50 draws). A test entry whose
depth bin has no calibration support (fewer than 50 calibration entries in the drawn units) receives the quantile of the deepest
supported bin. Reports cluster-equal pixel-90 coverage, the share of test entries outside calibration support, and the pooled
(non-stratified) coverage from the same draws for comparison.
usage: mondrian_depth.py RUN CAL_TAG TEST_TAG [TEST_TAG ...]   (writes runs/RUN/mondrian_<test>.json)
"""
import json, os, sys
import numpy as np
from evirest.evaluation.metrics import load_dump, conformal_q
from evirest import provenance
provenance.track()

ROOT = "/root/sate"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from raw_gbm import prep, ALPHA, DRAWS  # noqa: E402
from conformal_detail import DBINS  # noqa: E402
HEADS = ("feat", "feat_tta", "evid", "feat_rm", "evid_rm")
MIN_N = 50


def dbin(d):
    dist = np.rint(np.expm1(d["log_dist"])).astype(np.int64)
    b = np.full(len(dist), -1)
    for k, (lo, hi, _) in enumerate(DBINS):
        b[(dist >= lo) & (dist <= hi)] = k
    return b


def main():
    run, cal, tests = sys.argv[1], sys.argv[2], sys.argv[3:]
    c = prep(load_dump(f"{ROOT}/runs/{run}/dump_{cal}.npz")); cb = dbin(c)
    corder = np.argsort(c["group"], kind="stable")
    gcount = np.bincount(c["group"], minlength=c["G"]); cstart = np.r_[0, np.cumsum(gcount)[:-1]]
    cg = np.where(gcount > 0)[0]
    by_cl = {k: cg[c["clab"][cg] == k] for k in np.unique(c["clab"][cg])}
    for tag in tests:
        t = prep(load_dump(f"{ROOT}/runs/{run}/dump_{tag}.npz")); tb = dbin(t)
        tg = np.bincount(t["group"], minlength=t["G"]); okg = tg > 0
        tcl = t["clab"][np.flatnonzero(okg)]; ncl = np.bincount(tcl)
        out = {}
        for h in HEADS:
            cr, s = c["err"] / c[f"s_{h}"], t[f"s_{h}"].astype(np.float64)
            rows = []
            for r in range(DRAWS):
                rng = np.random.default_rng(1000 + r)
                gsel = np.array([by_cl[k][rng.integers(len(by_cl[k]))] for k in by_cl])
                # several entries per unit are needed for per-bin quantiles: take up to 8 entries per drawn group
                pick = np.concatenate([corder[cstart[g] + rng.choice(gcount[g], min(8, gcount[g]), replace=False)] for g in gsel])
                qb, last = {}, None
                for k in range(len(DBINS)):
                    m = cb[pick] == k
                    if m.sum() >= MIN_N:
                        qb[k] = conformal_q(cr[pick][m], ALPHA); last = qb[k]
                    else:
                        qb[k] = None
                q_pool = conformal_q(cr[pick], ALPHA)
                q_t = np.full(len(t["err"]), np.nan)
                unsupported = np.zeros(len(t["err"]), bool)
                prev = None
                for k in range(len(DBINS)):
                    q = qb[k]
                    if q is None:
                        q = prev; unsupported[tb == k] = True
                    prev = q if q is not None else prev
                    q_t[tb == k] = q if q is not None else q_pool
                cov = t["err"] <= q_t * s
                covp = t["err"] <= q_pool * s
                ce = lambda v: float(np.mean(np.bincount(tcl, weights=np.bincount(t["group"], weights=v, minlength=t["G"])[okg] / tg[okg])[ncl > 0] / ncl[ncl > 0]))
                rows.append(dict(cov_ce=ce(cov), cov_ce_pooled=ce(covp), width=float((2 * q_t * s).mean()), width_pooled=float((2 * q_pool * s).mean()),
                                 unsupported=float(unsupported.mean()), q_by_bin={DBINS[k][2]: qb[k] for k in qb}))
            out[h] = {k: dict(mean=float(np.mean([x[k] for x in rows])), p05=float(np.percentile([x[k] for x in rows], 5)),
                              p95=float(np.percentile([x[k] for x in rows], 95))) for k in ("cov_ce", "cov_ce_pooled", "width", "width_pooled", "unsupported")}
            out[h]["q_by_bin_mean"] = {lab: (None if all(x["q_by_bin"][lab] is None for x in rows) else float(np.mean([x["q_by_bin"][lab] for x in rows if x["q_by_bin"][lab] is not None]))) for lab in rows[0]["q_by_bin"]}
        res = dict(run=run, cal=cal, test=tag, min_n=MIN_N, bins=[b[2] for b in DBINS], heads=out)
        json.dump(res, open(f"{ROOT}/runs/{run}/mondrian_{tag}.json", "w"), indent=1)
        print(tag, {h: (round(v["cov_ce"]["mean"], 3), round(v["cov_ce_pooled"]["mean"], 3), round(v["unsupported"]["mean"], 2)) for h, v in out.items()}, flush=True)


if __name__ == "__main__":
    main()
