"""Stronger simple alternative (review round 5, RESEARCH.md §1.4h R5-1): a gradient-boosted model of the raw diagnostics.

HistGradientBoostingRegressor of log(|error| + 1e-4) on log raw_dis / raw_var / raw_audit / raw_rm (NaN where
undefined, plus a missingness flag for the re-mask audit), gap width, log distance to observed, mask family and band.
Fitted on the DEV dump only, applied unchanged to calibration and test (scale = exp(prediction)); no network features, no
neural head. Calibrated like the heads (normalized residual; one entry per calibration group, and the cluster-unit
reference analysis with its cluster-equal coverage; 50 draws, same seeds as conformal_detail.py) and ranked with the same
binned bootstrap (S2: groups; MODIS: whole tiles). evid_rm and feat are evaluated in the same pass for paired contrasts.
usage: raw_gbm.py RUN DEV_TAG CAL_TAG TEST_TAG [TEST_TAG ...]   (writes runs/RUN/rawgbm_<test>.json)
"""
import json, sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from evirest.evaluation.metrics import (load_dump, _raw_value, RAW_BASE, conformal_q, interval_score, spatial_clusters,
                                        binned_presort, binned_curve, RET)
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json

ROOT = "/root/sate"
ALPHA, DRAWS, NBOOT, EPS = 0.1, 50, 1000, 1e-4
I80 = int(np.argmin(np.abs(RET - 0.8)))
HEADS = ("raw_gbm", "evid_rm", "feat")
PARAMS = dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
              early_stopping=True, validation_fraction=0.1, random_state=0)


def features(d):
    raw = {h: _raw_value(d, h) for h in RAW_BASE}
    cols = [np.log(np.where(raw[h] > 0, raw[h], np.nan)) for h in RAW_BASE]
    cols += [np.isnan(raw["raw_rm"]).astype(np.float64), d["width"].astype(np.float64), d["log_dist"].astype(np.float64),
             d["family"].astype(np.float64), d["band"].astype(np.float64)]
    return np.stack(cols, 1)


CATEGORICAL = [False] * 4 + [False, False, False, True, True]  # family and band are categorical


def calibrate(c, t, heads, unit):
    """Pixel-90 coverage (group-equal; cluster-equal for cluster units) and entry-pooled interval score over 50 draws,
    with the calibration sampler of conformal_detail.py (one entry per group, or cluster -> group -> entry)."""
    corder = np.argsort(c["group"], kind="stable")
    gcount = np.bincount(c["group"], minlength=c["G"])
    cstart = np.r_[0, np.cumsum(gcount)[:-1]]
    cg = np.where(gcount > 0)[0]
    by_cl = {k: cg[c["clab"][cg] == k] for k in np.unique(c["clab"][cg])}
    tg = np.bincount(t["group"], minlength=t["G"])
    okg = tg > 0
    tcl = t["clab"][np.flatnonzero(okg)]
    ncl = np.bincount(tcl)
    out = {}
    for h in heads:
        cr = c["err"] / c[f"s_{h}"]
        rows = []
        for r in range(DRAWS):
            rng = np.random.default_rng(1000 + r)
            gsel = cg if unit == "group" else np.array([by_cl[k][rng.integers(len(by_cl[k]))] for k in by_cl])
            pick = corder[cstart[gsel] + (rng.random(len(gsel)) * gcount[gsel]).astype(int)]
            q = conformal_q(cr[pick], ALPHA)
            s = t[f"s_{h}"]
            cov = t["err"] <= q * s
            gcov = np.bincount(t["group"], weights=cov, minlength=t["G"])[okg] / tg[okg]
            ce = np.bincount(tcl, weights=gcov)[ncl > 0] / ncl[ncl > 0]
            isc = interval_score(t["xhat"] - q * s, t["xhat"] + q * s, t["x"], ALPHA)
            rows.append(dict(q=q, cov_entry=float(cov.mean()), cov_ge=float(gcov.mean()), cov_ce=float(ce.mean()),
                             is_entry=float(isc.mean())))
        out[h] = {k: dict(mean=float(np.mean([x[k] for x in rows])), p05=float(np.percentile([x[k] for x in rows], 5)),
                          p95=float(np.percentile([x[k] for x in rows], 95))) for k in rows[0]}
    return dict(n_cal_units=int(len(cg) if unit == "group" else len(by_cl)), heads=out)


def ranking(t, heads, unit_lab):
    """Relative MAE@80 contrasts, (m_comparator - m_evid_rm) / m_comparator, with a bootstrap over `unit_lab`."""
    ginv, G = np.unique(unit_lab, return_inverse=True)[1], len(np.unique(unit_lab))
    pre = {h: binned_presort(t, t[f"s_{h}"], ginv, G, {"err": t["err"]}) for h in heads}
    m80 = lambda h, w: binned_curve(pre[h], w, "err")[I80]
    w0 = np.ones(G)
    pairs = [("raw_gbm", "evid_rm"), ("feat", "evid_rm"), ("feat", "raw_gbm")]
    est = {f"{a}_vs_{b}": (m80(a, w0) - m80(b, w0)) / m80(a, w0) for a, b in pairs}
    rng = np.random.default_rng(11)
    bs = {k: [] for k in est}
    for _ in range(NBOOT):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        for a, b in pairs:
            bs[f"{a}_vs_{b}"].append((m80(a, w) - m80(b, w)) / m80(a, w))
    return {k: dict(est=float(v), lo=float(np.percentile(bs[k], 2.5)), hi=float(np.percentile(bs[k], 97.5)))
            for k, v in est.items()} | {"mae80": {h: float(m80(h, w0)) for h in heads}, "n_boot_units": int(G)}


def prep(d):
    d["err"] = np.abs(d["xhat"] - d["x"]).astype(np.float64)
    d["G"] = int(d["group"].max()) + 1
    lab, cname = spatial_clusters(d)
    d["clab"], d["cname"] = lab, cname
    return d


def main():
    run, dev, cal, tests = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    t0 = time.time()
    D = load_dump(f"{ROOT}/runs/{run}/dump_{dev}.npz")
    X = features(D)
    y = np.log(np.abs(D["xhat"] - D["x"]).astype(np.float64) + EPS)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(y), min(len(y), 2_000_000), replace=False)
    model = HistGradientBoostingRegressor(categorical_features=CATEGORICAL, **PARAMS).fit(X[idx], y[idx])
    hold = np.setdiff1d(np.arange(len(y)), idx)[:500_000] if len(y) > len(idx) else idx[:200_000]
    r2_dev = float(model.score(X[hold], y[hold]))
    print("fitted", run, dev, "n_iter", model.n_iter_, "R2 log|err| (dev hold-out)", round(r2_dev, 3), f"{time.time() - t0:.0f}s",
          flush=True)
    del D, X, y
    C = prep(load_dump(f"{ROOT}/runs/{run}/dump_{cal}.npz"))
    C["s_raw_gbm"] = np.exp(model.predict(features(C)))
    for tag in tests:
        T = prep(load_dump(f"{ROOT}/runs/{run}/dump_{tag}.npz"))
        T["s_raw_gbm"] = np.exp(model.predict(features(T)))
        assert np.isfinite(T["s_raw_gbm"]).all() and (T["s_raw_gbm"] > 0).all()
        tile_or_group = (T["clab"][T["group"]] if T["cname"] == "tile" else T["group"])
        res = dict(run=run, dev=dev, cal=cal, test=tag, model=dict(PARAMS, n_iter=int(model.n_iter_), n_fit=int(len(idx)),
                                                                    r2_log_error_dev_holdout=r2_dev),
                   ranking_unit="tile" if T["cname"] == "tile" else "group", ranking=ranking(T, HEADS, tile_or_group),
                   calibration={"group": calibrate(C, T, HEADS, "group"), f"cluster ({C['cname']})": calibrate(C, T, HEADS, "cluster")})
        fn = f"{ROOT}/runs/{run}/rawgbm_{tag}.json"
        json.dump(res, open(fn, "w"), indent=1)
        rk = res["ranking"]
        print(tag, {k: round(100 * v["est"], 2) for k, v in rk.items() if isinstance(v, dict) and "est" in v},
              {u: {h: round(v["heads"][h]["cov_ge"]["mean"], 3) for h in HEADS} for u, v in res["calibration"].items()},
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
