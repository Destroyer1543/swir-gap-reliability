"""Interval score with the same weighting as cluster-equal coverage (RESEARCH.md §1.4j J2).

For each score: pixel-90 calibration with group units and with cluster units (raw_gbm.calibrate's sampler and seeds, 50 draws);
IS averaged within groups, then within clusters, then over clusters, alongside the entry-pooled IS. Contrasts IS(score) -
IS(evid_rm): per-cluster IS averaged over draws, paired bootstrap of test clusters (2,000 draws), plus the 5-95% spread of the
contrast over calibration draws (a different quantity: calibration-sample variability, not test uncertainty).
usage: reference_is.py RUN CAL_TAG TEST_TAG [TEST_TAG ...] --spec TAG --gbm TAG [--joint RUN]
       (writes runs/RUN/refis_<test>.json)
"""
import argparse, json, os, sys
import numpy as np
import joblib
from evirest.evaluation.metrics import load_dump, conformal_q, raw_scales, load_raw_spec
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json

ROOT = "/root/sate"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from raw_gbm import prep, features, ALPHA, DRAWS  # noqa: E402
BASE = ["evid_rm", "evid", "feat_rm", "feat", "feat_tta", "raw_dis", "raw_rm", "raw_fit", "raw_gbm"]


def load(run, tag, spec, gbm, jrun):
    d = prep(load_dump(f"{ROOT}/runs/{run}/dump_{tag}.npz"))
    raw_scales(d, [h for h in BASE if h.startswith("raw_") and h != "raw_gbm"], spec)
    d["s_raw_gbm"] = np.exp(gbm.predict(features(d)))
    if jrun:
        J = load_dump(f"{ROOT}/runs/{jrun}/dump_{tag}.npz")
        for k in ("chip", "rep", "band", "r", "c"):
            assert np.array_equal(J[k], d[k]), f"{tag}: joint entries differ in {k}"
        d["xhat_joint"], d["s_joint"] = J["xhat"].astype(np.float64), J["s_joint"].astype(np.float64)
        d["err_joint"] = np.abs(d["xhat_joint"] - d["x"]).astype(np.float64)
    return d


def run_unit(c, t, heads, unit):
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
    out, per = {}, {}
    for h in heads:
        ek = "err_joint" if h == "joint" else "err"
        cr, s = c[ek] / c[f"s_{h}"], t[f"s_{h}"].astype(np.float64)
        rows = []
        for r in range(DRAWS):
            rng = np.random.default_rng(1000 + r)
            gsel = cg if unit == "group" else np.array([by_cl[k][rng.integers(len(by_cl[k]))] for k in by_cl])
            pick = corder[cstart[gsel] + (rng.random(len(gsel)) * gcount[gsel]).astype(int)]
            q = conformal_q(cr[pick], ALPHA)
            isc = 2 * q * s + (2 / ALPHA) * np.maximum(t[ek] - q * s, 0)
            gis = np.bincount(t["group"], weights=isc, minlength=t["G"])[okg] / tg[okg]
            rows.append((np.bincount(tcl, weights=gis)[keep] / ncl[keep], float(isc.mean())))
        cl = np.stack([x[0] for x in rows])  # draws x clusters
        per[h] = cl
        ce = cl.mean(1)
        out[h] = dict(is_ce=dict(mean=float(ce.mean()), p05=float(np.percentile(ce, 5)), p95=float(np.percentile(ce, 95))),
                      is_entry=float(np.mean([x[1] for x in rows])))
    C = per["evid_rm"].shape[1]
    rng = np.random.default_rng(11)
    W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(2000)]).astype(float)
    base = per["evid_rm"].mean(0)
    con = {}
    for h in heads:
        if h == "evid_rm":
            continue
        d = per[h].mean(0) - base
        bs = (W @ d) / W.sum(1)
        dr = (per[h] - per["evid_rm"]).mean(1)
        con[h] = dict(est=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                      draw_p05=float(np.percentile(dr, 5)), draw_p95=float(np.percentile(dr, 95)))
    return dict(heads=out, minus_evid_rm=con, n_test_clusters=int(C))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("cal")
    ap.add_argument("tests", nargs="+")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--gbm", required=True)
    ap.add_argument("--joint", default=None)
    a = ap.parse_args()
    spec = load_raw_spec(a.run, a.spec)
    gbm = joblib.load(f"{ROOT}/runs/{a.run}/gbm_{a.gbm}.joblib")
    c = load(a.run, a.cal, spec, gbm, a.joint)
    heads = BASE + (["joint"] if a.joint else [])
    for tag in a.tests:
        t = load(a.run, tag, spec, gbm, a.joint)
        res = dict(run=a.run, cal=a.cal, test=tag, cluster_name=t["cname"], group=run_unit(c, t, heads, "group"),
                   cluster=run_unit(c, t, heads, "cluster"))
        json.dump(res, open(f"{ROOT}/runs/{a.run}/refis_{tag}.json", "w"), indent=1)
        print(tag, {u: {h: round(1e3 * v["is_ce"]["mean"], 1) for h, v in res[u]["heads"].items()} for u in ("group", "cluster")}, flush=True)


if __name__ == "__main__":
    main()
