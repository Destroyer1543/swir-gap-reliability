"""Uncertainty used to *inform* product use (review lead claim 3) instead of censoring pixels.

(A) Decision-aware index rule. Index g = ND(NIR, SWIR) (NDMI for B11 entries, NBR for B12). Index scale
    sigma_g = first-order propagation of the reflectance scale (analyze.index_scale). Pixel conformal multiplier on
    CAL (one eligible entry per group, alpha = 0.1) -> interval g_hat +- q sigma_g. A threshold decision (g > t) is
    *made* when the interval excludes t. Reported per head: decision rate and error rate among made decisions; and
    error rate when the most confident p% of decisions are made (confidence = |g_hat - t| / sigma_g; the 'const' head
    ranks by distance to threshold alone - the natural baseline). Thresholds t in {0.0, 0.1, 0.2, 0.3}.
(B) Region-level intervals for the area mean of the reconstruct-all estimator. Region = (chip, rep) central 128x128;
    region error E = sum_hidden (g_hat - g) / N_eligible; region scale S = sum_hidden sigma_g / N_eligible (errors
    treated as fully correlated). Conformal on CAL regions (one region per group, 50 draws, alpha = 0.1).
    Reported: group-equal coverage, mean width, matched-coverage width, per head.
Group bootstrap CIs (500) for (A) differences vs feat at matched decision rate.
usage: decision_region.py RUN TEST_TAG CAL_TAG [--heads const,feat,evid_rm]
"""
import argparse, json
import numpy as np
import pandas as pd
from evirest.evaluation.metrics import load_dump, nd, conformal_q
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = "/root/sate"
DEN_MIN = 0.05
THR = (0.0, 0.1, 0.2, 0.3)
RATES = (0.8, 0.9, 0.95)


def prep(d, heads):
    with np.errstate(divide="ignore", invalid="ignore"):
        d["g_ref"], d["g_hat"] = nd(d["nir"], d["x"]), nd(d["nir"], d["xhat"])
    d["elig"] = ((d["nir"] + d["x"]) >= DEN_MIN) & ((d["nir"] + d["xhat"]) >= DEN_MIN)
    den = np.maximum(d["nir"] + d["xhat"], DEN_MIN)
    for h in heads:
        d[f"sg_{h}"] = 2 * np.abs(d["nir"]) / den ** 2 * d[f"s_{h}"]
    return d


def pick_one_per_group(g, rng):
    order = np.argsort(g, kind="stable")
    cnt = np.bincount(g)
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    ok = np.where(cnt > 0)[0]
    return order[start[ok] + (rng.random(len(ok)) * cnt[ok]).astype(int)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("test")
    ap.add_argument("cal")
    ap.add_argument("--heads", default="const,feat,evid_rm")
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--nboot", type=int, default=500)
    ap.add_argument("--regions_only", action="store_true")
    a = ap.parse_args()
    heads = a.heads.split(",")
    c = prep(load_dump(f"{ROOT}/runs/{a.run}/dump_{a.cal}.npz"), heads)
    t = prep(load_dump(f"{ROOT}/runs/{a.run}/dump_{a.test}.npz"), heads)
    out = dict(meta=dict(run=a.run, test=a.test, cal=a.cal, heads=heads), decisions={}, regions={})
    if not a.regions_only:  # (A) superseded by decision2.py (prediction-only eligibility, literal margin)
        # ---------------- (A) decisions
        ce, te = c["elig"], t["elig"]
        cg = c["group"][ce]
        qs = {h: [] for h in heads}
        for r in range(a.draws):
            pick = pick_one_per_group(cg, np.random.default_rng(100 + r))
            for h in heads:
                sc = (np.abs(c["g_hat"] - c["g_ref"]) / c[f"sg_{h}"])[ce][pick]
                qs[h].append(conformal_q(sc, 0.1))
        q = {h: float(np.median(qs[h])) for h in heads}
        out["decisions"]["q_median_over_draws"] = q
        G = t["group"][te]
        ug, ginv = np.unique(G, return_inverse=True)
        NG = len(ug)
        gh, gr, band = t["g_hat"][te], t["g_ref"][te], t["band"][te]
        for b, idx_name in ((0, "ndmi"), (1, "nbr")):
            mb = band == b
            for thr in THR:
                wrong = ((gh > thr) != (gr > thr))[mb]
                gi = ginv[mb]
                res = dict(base_error_all=float(wrong.mean()))
                conf = {}
                for h in heads:
                    sg = t[f"sg_{h}"][te][mb]
                    z = np.abs(gh[mb] - thr) / sg
                    conf[h] = z
                    made = z > q[h]  # interval excludes the threshold
                    res[f"{h}_rule_decided"] = float(made.mean())
                    res[f"{h}_rule_error"] = float(wrong[made].mean()) if made.any() else float("nan")
                # matched decision rate: most confident p% decided (group-weighted bootstrap of error-rate differences)
                order = {h: np.argsort(-conf[h], kind="stable") for h in heads}

                def err_at(w):
                    o = {}
                    for h in heads:
                        ww = w[gi[order[h]]]
                        cw = np.cumsum(ww)
                        cerr = np.cumsum(ww * wrong[order[h]])
                        for p in RATES:
                            k = min(np.searchsorted(cw, p * cw[-1]), len(cw) - 1)
                            o[f"{h}@{p}"] = cerr[k] / cw[k]
                    return o
                est = err_at(np.ones(NG))
                rng = np.random.default_rng(9)
                boots = [err_at(np.bincount(rng.integers(0, NG, NG), minlength=NG).astype(float)) for _ in range(a.nboot)]
                for p in RATES:
                    for h in heads:
                        res[f"{h}_err@{int(100 * p)}"] = float(est[f"{h}@{p}"])
                    for h in heads:
                        if h == "feat":
                            continue
                        diff = np.array([(bb[f"feat@{p}"] - bb[f"{h}@{p}"]) / max(bb[f"feat@{p}"], 1e-12) for bb in boots])
                        e0 = (est[f"feat@{p}"] - est[f"{h}@{p}"]) / max(est[f"feat@{p}"], 1e-12)
                        res[f"rel_{h}_vs_feat@{int(100 * p)}"] = dict(est=float(e0), lo=float(np.percentile(diff, 2.5)),
                                                                       hi=float(np.percentile(diff, 97.5)))
                out["decisions"][f"{idx_name}@{thr}"] = res
                print(idx_name, thr, {k: (round(v, 4) if isinstance(v, float) else round(v["est"], 3)) for k, v in res.items() if "@90" in k or "rule" in k}, flush=True)

    # ---------------- (B) region-level intervals (reconstruct-all area mean)
    def regions(d):
        assert d["rep"].max() < 16, "region key chip*16+rep needs < 16 replicates"
        m = d["elig"]
        key = (d["chip"].astype(np.int64) * 16 + d["rep"]) * 2 + d["band"]
        df = pd.DataFrame(dict(key=key[m], e=(d["g_hat"] - d["g_ref"])[m], g=d["group"][m],
                               **{h: d[f"sg_{h}"][m] for h in heads}, **{h + "_sq": d[f"sg_{h}"][m] ** 2 for h in heads}))
        R = df.groupby("key").agg(e=("e", "sum"), g=("g", "first"), **{h: (h, "sum") for h in heads},
                                  **{h + "_sq": (h + "_sq", "sum") for h in heads})
        sk = (d["summ_chip"].astype(np.int64) * 16 + d["summ_rep"])
        nel = pd.Series(np.r_[d["summ_n_elig_g1"], d["summ_n_elig_g2"]], index=np.r_[sk * 2, sk * 2 + 1])
        nel = nel[~nel.index.duplicated()]
        R["n"] = nel.reindex(R.index).values
        R = R[R.n > 0]
        R["E"] = R.e / R.n
        for h in heads:
            R[f"S_{h}"] = R[h] / R.n  # fully correlated errors
            R[f"S_{h}_ind"] = np.sqrt(R[h + "_sq"]) / R.n  # independent errors
        R["band"] = R.index.values % 2
        return R
    Rc, Rt = regions(c), regions(t)
    for b, idx_name in ((0, "ndmi"), (1, "nbr")):
        rc, rt = Rc[Rc.band == b], Rt[Rt.band == b]
        gcodes = pd.factorize(rt.g)[0]
        res = dict(n_regions=int(len(rt)), n_groups=int(gcodes.max() + 1), mean_abs_region_error=float(np.abs(rt.E).mean()))
        for h in [x + sfx for x in heads for sfx in ("", "_ind")]:
            covs, widths = [], []
            ratio_c = (np.abs(rc.E) / rc[f"S_{h}"]).values
            ratio_t = (np.abs(rt.E) / rt[f"S_{h}"]).values
            for r in range(a.draws):
                pick = pick_one_per_group(pd.factorize(rc.g)[0], np.random.default_rng(500 + r))
                qq = conformal_q(ratio_c[pick], 0.1)
                cov = ratio_t <= qq
                gc = np.bincount(gcodes, weights=cov) / np.bincount(gcodes)
                covs.append(gc.mean())
                widths.append(float(np.mean(2 * qq * rt[f"S_{h}"].values)))
            qm = float(np.quantile(ratio_t, 0.9))
            res[h] = dict(cov_ge=float(np.mean(covs)), cov_p05=float(np.percentile(covs, 5)), cov_p95=float(np.percentile(covs, 95)),
                          width=float(np.mean(widths)), matched90_width=float(np.mean(2 * qm * rt[f"S_{h}"].values)))
        out["regions"][idx_name] = res
        print("regions", idx_name, {h: (round(v["cov_ge"], 3), round(1e4 * v["width"], 2), round(1e4 * v["matched90_width"], 2)) for h, v in res.items() if isinstance(v, dict)}, flush=True)
    fn = f"{ROOT}/runs/{a.run}/decision_region_{a.test}.json"
    json.dump(out, open(fn, "w"), indent=1)
    print("wrote", fn)


if __name__ == "__main__":
    main()
