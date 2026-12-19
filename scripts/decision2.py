"""Index-threshold decisions from reconstructed SWIR (review round 2; exploratory, not confirmatory).

Index g = ND(NIR, SWIR) (NDMI for B11 entries, NBR for B12); decision "g > t", t in {0.0, 0.1, 0.2, 0.3}.
Eligibility is PREDICTION-ONLY: NIR + SWIR_hat >= 0.05 (the hidden reference is used only to score errors).
Index scale of head h: sigma_g = 2|NIR| / max(NIR + SWIR_hat, 0.05)^2 * s_h (first-order propagation; for the
'const' head this is a Jacobian-only scale, not a constant).

(A) Selective ranking at a fixed decision rate p in {0.8, 0.9, 0.95}: decide the p most confident entries.
    Confidence = |g_hat - t| (literal distance to threshold, 'margin') or |g_hat - t| / sigma_g (standardized
    margin, per head). A per-head scalar conformal multiplier does not change this ordering, so (A) measures the
    value of the standardized margin, not of calibration. Reported: error rate among decided entries, errors per
    million decided entries, absolute and relative differences, with group and spatial-cluster bootstrap CIs
    (S2: 2-degree macro-cells; MODIS: tiles). Bootstrap uses the binned approximation (K score-ordered bins);
    point estimates are exact.
(B) Deployed interval-exclusion rule: ONE calibration draw (draw 0, numpy seed 100; one eligible CAL entry per calibration group,
    alpha = 0.1), calibrated SEPARATELY per index (NDMI on B11 entries, NBR on B12 entries), gives q_h; a decision
    is made where [g_hat -+ q_h sigma_g] excludes t. With spatial-cluster units the calibration draw is
    hierarchical, as in conformal_detail.py: one group uniformly per cluster, then one entry uniformly within it. Reported for the deployed
    draw: decided fraction, error rate among decided, errors per million eligible entries, test index-interval
    coverage (entry-pooled, group-equal and cluster-equal hierarchical: cluster, then group, then entry; the latter is
    the population matching cluster-unit calibration). The spread over 50 calibration draws is reported as variability
    CONDITIONAL on the fixed calibration dataset. Marginal interval coverage does not imply error control among
    decided entries; that error rate is reported empirically. Also with one CAL entry per spatial cluster.

usage: decision2.py RUN TEST_TAG CAL_TAG [--heads const,feat,feat_tta,evid_rm] [--nboot 1000] [--K 4000]
"""
import argparse, json
import numpy as np
import pandas as pd
from evirest.evaluation.metrics import load_dump, conformal_q, BANDS_PRESENT, spatial_clusters
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = "/root/sate"
DEN_MIN = 0.05
THR = (0.0, 0.1, 0.2, 0.3)
RATES = (0.8, 0.9, 0.95)
ALPHA = 0.1


def prep(d, heads):
    d["elig"] = (d["nir"] + d["xhat"]) >= DEN_MIN  # prediction-only
    d["g_hat"] = (d["nir"] - d["xhat"]) / np.maximum(d["nir"] + d["xhat"], 1e-6)
    d["g_ref"] = (d["nir"] - d["x"]) / np.maximum(d["nir"] + d["x"], 1e-6)
    den = np.maximum(d["nir"] + d["xhat"], DEN_MIN)
    for h in heads:
        d[f"sg_{h}"] = np.maximum(2 * np.abs(d["nir"]) / den ** 2 * d[f"s_{h}"], 1e-9)
    return d


def pick_one_per(lab, rng):
    order = np.argsort(lab, kind="stable")
    cnt = np.bincount(lab)
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    ok = np.where(cnt > 0)[0]
    return order[start[ok] + (rng.random(len(ok)) * cnt[ok]).astype(int)]


def pick_hier(clab, glab, rng):
    """One entry per cluster: a group uniformly among the cluster's groups, then an entry uniformly within it."""
    gpick = []
    order = np.lexsort((glab, clab))
    cl, gl = clab[order], glab[order]
    cstart = np.r_[0, np.flatnonzero(np.diff(cl)) + 1]
    cend = np.r_[cstart[1:], len(cl)]
    for s0, s1 in zip(cstart, cend):
        gs = gl[s0:s1]
        gb = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]  # group boundaries within the cluster
        ge = np.r_[gb[1:], len(gs)]
        j = rng.integers(len(gb))
        gpick.append(order[s0 + gb[j] + rng.integers(ge[j] - gb[j])])
    return np.array(gpick)


def exact_at(conf, wrong, rates):
    """Error rate among the most confident p (ties: random but fixed)."""
    n = len(conf)
    perm = np.random.default_rng(0).permutation(n)
    o = perm[np.argsort(-conf[perm], kind="stable")]
    cw = np.cumsum(wrong[o], dtype=np.float64)
    return {p: cw[max(int(np.ceil(p * n)) - 1, 0)] / max(int(np.ceil(p * n)), 1) for p in rates}


def presort(conf, wrong, ginv, G, K):
    n = len(conf)
    perm = np.random.default_rng(0).permutation(n)
    o = perm[np.argsort(-conf[perm], kind="stable")]
    kb = (np.arange(n) * K) // n
    key = kb * G + ginv[o]
    N = np.bincount(key, minlength=K * G).reshape(K, G).astype(np.float64)
    W = np.bincount(key, weights=wrong[o].astype(np.float64), minlength=K * G).reshape(K, G)
    return N, W


def binned_at(pre, w, rates):
    N, W = pre
    n, e = N @ w, W @ w
    cn, ce = np.cumsum(n), np.cumsum(e)
    out = {}
    for p in rates:
        T = p * cn[-1]
        k = min(int(np.searchsorted(cn, T)), len(cn) - 1)
        pn, pe = (cn[k - 1], ce[k - 1]) if k > 0 else (0.0, 0.0)
        frac = (T - pn) / n[k] if n[k] > 0 else 0.0
        out[p] = (pe + frac * e[k]) / max(T, 1e-12)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("test")
    ap.add_argument("cal")
    ap.add_argument("--heads", default="const,feat,feat_tta,evid_rm")
    ap.add_argument("--main", default="evid_rm")
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--K", type=int, default=4000)
    a = ap.parse_args()
    t = load_dump(f"{ROOT}/runs/{a.run}/dump_{a.test}.npz")
    heads = [h for h in a.heads.split(",") if f"s_{h}" in t]
    t = prep(t, heads)
    c = prep(load_dump(f"{ROOT}/runs/{a.run}/dump_{a.cal}.npz"), heads)
    lab_t, cname = spatial_clusters(t)
    lab_c, _ = spatial_clusters(c)
    te = t["elig"]
    G = len(t["_groups"])
    ginv = t["group"][te]
    gh, gr, band = t["g_hat"][te], t["g_ref"][te], t["band"][te]
    out = dict(meta=dict(run=a.run, test=a.test, cal=a.cal, heads=heads, cluster=cname, n_groups=int(G),
                         n_clusters=int(lab_t.max() + 1), n_eligible=int(te.sum()), n_entries=int(len(te)),
                         ref_den_le_0=int(((t["nir"] + t["x"]) <= 0)[te].sum()), K=a.K, nboot=a.nboot,
                         note="exploratory; prediction-only eligibility"), selective={}, rule={})
    rng = np.random.default_rng(9)
    boot_w = {"group": [np.bincount(rng.integers(0, G, G), minlength=G).astype(float) for _ in range(a.nboot)]}
    Kc = lab_t.max() + 1
    rng = np.random.default_rng(10)
    boot_w[cname] = [np.bincount(rng.integers(0, Kc, Kc), minlength=Kc).astype(float)[lab_t] for _ in range(a.nboot)]
    scores = ["margin"] + heads
    comps = [s for s in scores if s != a.main]
    # ---------------- (A) selective ranking at matched decision rate
    for b in BANDS_PRESENT(t):
        idx_name = ("ndmi", "nbr")[b]
        mb = band == b
        for thr in THR:
            wrong = ((gh > thr) != (gr > thr))[mb]
            conf = {"margin": np.abs(gh[mb] - thr)}
            for h in heads:
                conf[h] = np.abs(gh[mb] - thr) / t[f"sg_{h}"][te][mb]
            res = dict(n=int(mb.sum()), base_error_all=float(wrong.mean()), base_errors_per_million=float(1e6 * wrong.mean()))
            est = {s: exact_at(conf[s], wrong, RATES) for s in scores}
            for s in scores:
                for p in RATES:
                    res[f"{s}_err@{int(100 * p)}"] = float(est[s][p])
            pre = {s: presort(conf[s], wrong, ginv[mb], G, a.K) for s in scores}
            bins0 = {s: binned_at(pre[s], np.ones(G), RATES) for s in scores}
            res["binned_minus_exact_max"] = float(max(abs(bins0[s][p] - est[s][p]) for s in scores for p in RATES))
            for scheme, ws in boot_w.items():
                bt = [{s: binned_at(pre[s], w, RATES) for s in scores} for w in ws]
                for p in RATES:
                    for s in comps:
                        k = f"{a.main}_vs_{s}@{int(100 * p)}"
                        absd = np.array([1e6 * (r[s][p] - r[a.main][p]) for r in bt])  # fewer errors per million
                        rel = np.array([(r[s][p] - r[a.main][p]) / max(r[s][p], 1e-12) for r in bt])
                        e_abs = 1e6 * (est[s][p] - est[a.main][p])
                        e_rel = (est[s][p] - est[a.main][p]) / max(est[s][p], 1e-12)
                        res.setdefault(k, dict(abs_per_million=float(e_abs), rel=float(e_rel)))
                        res[k][f"abs_ci_{scheme}"] = [float(np.percentile(absd, 2.5)), float(np.percentile(absd, 97.5))]
                        res[k][f"rel_ci_{scheme}"] = [float(np.percentile(rel, 2.5)), float(np.percentile(rel, 97.5))]
            out["selective"][f"{idx_name}@{thr}"] = res
            print(idx_name, thr, {k: round(v["rel"], 3) for k, v in res.items() if isinstance(v, dict) and "@90" in k}, flush=True)
    # ---------------- (B) deployed interval-exclusion rule
    for unit in ("group", cname):
        ru = {}
        for b in BANDS_PRESENT(t):
            idx_name = ("ndmi", "nbr")[b]
            ce = c["elig"] & (c["band"] == b)  # per-index calibration
            gcal = c["group"][ce]
            ccal = lab_c[c["group"]][ce]
            qd = {h: [] for h in heads}
            for r in range(a.draws):
                rng_r = np.random.default_rng(100 + r)
                pick = pick_one_per(gcal, rng_r) if unit == "group" else pick_hier(ccal, gcal, rng_r)
                for h in heads:
                    qd[h].append(conformal_q((np.abs(c["g_hat"] - c["g_ref"]) / c[f"sg_{h}"])[ce][pick], ALPHA))
            n_cal = int(len(np.unique(gcal if unit == "group" else ccal)))
            ru[f"{idx_name}|n_cal_units"] = n_cal
            ru[f"{idx_name}|quantile_rank"] = int(np.ceil((n_cal + 1) * (1 - ALPHA)))
            mb = band == b
            gi = ginv[mb]
            ok = np.bincount(gi, minlength=G) > 0
            cl_of = lab_t[np.flatnonzero(ok)]  # cluster of each test group with eligible entries
            n_g_in_cl = np.bincount(cl_of)
            has_cl = n_g_in_cl > 0
            for h in heads:
                sg = t[f"sg_{h}"][te][mb]
                cov_e = np.abs(gh[mb] - gr[mb]) / sg
                rows = []
                for r, q in enumerate(qd[h]):
                    covered = cov_e <= q
                    cg = np.bincount(gi, weights=covered, minlength=G)[ok] / np.bincount(gi, minlength=G)[ok]
                    cc = np.bincount(cl_of, weights=cg, minlength=len(n_g_in_cl))[has_cl] / n_g_in_cl[has_cl]
                    row = dict(q=float(q), cov=float(covered.mean()), cov_ge=float(cg.mean()), cov_ce=float(cc.mean()))
                    for thr in THR:
                        wrong = ((gh[mb] > thr) != (gr[mb] > thr))
                        made = np.abs(gh[mb] - thr) > q * sg
                        row[f"decided@{thr}"] = float(made.mean())
                        row[f"err_among_decided@{thr}"] = float(wrong[made].mean()) if made.any() else float("nan")
                        row[f"errors_per_million_eligible@{thr}"] = float(1e6 * (wrong & made).mean())
                    rows.append(row)
                dep = rows[0]
                spread = {k: [float(np.percentile([r[k] for r in rows], 5)), float(np.percentile([r[k] for r in rows], 95))]
                          for k in rows[0]}
                ru[f"{idx_name}|{h}"] = dict(deployed=dep, p05_p95_over_cal_draws=spread)
        out["rule"][f"cal_unit={unit}"] = ru
        print("rule", unit, n_cal, {k: (round(v["deployed"]["cov"], 3), round(v["deployed"]["decided@0.1"], 3),
                                        round(1e6 * v["deployed"]["err_among_decided@0.1"], 1))
                                    for k, v in ru.items() if isinstance(v, dict)}, flush=True)
    fn = f"{ROOT}/runs/{a.run}/decision2_{a.test}.json"
    json.dump(out, open(fn, "w"), indent=1)
    print("wrote", fn)


if __name__ == "__main__":
    main()
