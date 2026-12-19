"""Validation of the binned bootstrap approximation (review round 2) on IDENTICAL bootstrap draws.

For each bootstrap weight vector (group and spatial-cluster resampling) the exact group-weighted selective curve
(entries in score order, cumulative weights, fractional crossing entry) is compared with the binned curve for
K in {1000, 2000, 4000, 8000}. Statistics: relative AURC_0.5 and MAE@80 improvement (main vs comparator), MAE@95,
and a rare-event statistic (NDMI@0.1 threshold-decision error rate among the 95% most confident entries,
standardized margin). Reported: max / mean |binned - exact| over draws and the 95% percentile CIs from both.

usage: binned_validate.py RUN TEST_TAG [--main evid_rm] [--comp feat] [--nboot 200]
"""
import argparse, json, time
import numpy as np
from evirest.evaluation.metrics import load_dump, RET, aurc, binned_presort, binned_curve, BANDS_PRESENT, spatial_clusters
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = "/root/sate"
I80 = int(np.argmin(np.abs(RET - 0.8)))
I95 = int(np.argmin(np.abs(RET - 0.95)))
KS = (1000, 2000, 4000, 8000)


def exact_presort(d, score):
    out = []
    for b in BANDS_PRESENT(d):
        m = np.where(d["band"] == b)[0]
        perm = np.random.default_rng(0).permutation(len(m))
        o = m[perm[np.argsort(score[m][perm], kind="stable")]]
        out.append((d["group"][o], d["err"][o]))
    return out


def exact_curve(pre, w, ret=RET):
    cs = []
    for g, e in pre:
        ww = w[g]
        cw = np.cumsum(ww)
        ce = np.cumsum(ww * e)
        T = ret * cw[-1]
        k = np.clip(np.searchsorted(cw, T), 0, len(cw) - 1)
        pw = np.where(k > 0, cw[k - 1], 0.0)
        pe = np.where(k > 0, ce[k - 1], 0.0)
        cs.append((pe + (T - pw) * e[k]) / np.maximum(T, 1e-12))
    return np.mean(cs, 0)


def stats(cm, cn):
    return dict(rel_aurc=(aurc(cn) - aurc(cm)) / aurc(cn), rel_mae80=(cn[I80] - cm[I80]) / cn[I80],
                mae95_main=cm[I95], mae80_main=cm[I80])


def dec_presort_exact(conf, wrong, g):
    perm = np.random.default_rng(0).permutation(len(conf))
    o = perm[np.argsort(-conf[perm], kind="stable")]
    return g[o], wrong[o].astype(np.float64)


def dec_exact(pre, w, p=0.95):
    g, e = pre
    ww = w[g]
    cw, ce = np.cumsum(ww), np.cumsum(ww * e)
    T = p * cw[-1]
    k = min(int(np.searchsorted(cw, T)), len(cw) - 1)
    pw, pe = (cw[k - 1], ce[k - 1]) if k > 0 else (0.0, 0.0)
    return (pe + (T - pw) * e[k]) / T


def dec_binned_pre(conf, wrong, g, G, K):
    perm = np.random.default_rng(0).permutation(len(conf))
    o = perm[np.argsort(-conf[perm], kind="stable")]
    kb = (np.arange(len(o)) * K) // len(o)
    key = kb * G + g[o]
    return (np.bincount(key, minlength=K * G).reshape(K, G).astype(np.float64),
            np.bincount(key, weights=wrong[o].astype(np.float64), minlength=K * G).reshape(K, G))


def dec_binned(pre, w, p=0.95):
    N, W = pre
    n, e = N @ w, W @ w
    cn, ce = np.cumsum(n), np.cumsum(e)
    T = p * cn[-1]
    k = min(int(np.searchsorted(cn, T)), len(cn) - 1)
    pn, pe = (cn[k - 1], ce[k - 1]) if k > 0 else (0.0, 0.0)
    return (pe + ((T - pn) / n[k] if n[k] > 0 else 0.0) * e[k]) / T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("test")
    ap.add_argument("--main", default="evid_rm")
    ap.add_argument("--comp", default="feat")
    ap.add_argument("--nboot", type=int, default=200)
    a = ap.parse_args()
    d = load_dump(f"{ROOT}/runs/{a.run}/dump_{a.test}.npz")
    d["err"] = np.abs(d["xhat"] - d["x"]).astype(np.float64)
    G = len(d["_groups"])
    lab, cname = spatial_clusters(d)
    t0 = time.time()
    ex = {n: exact_presort(d, d[f"s_{n}"]) for n in (a.main, a.comp)}
    bn = {K: {n: binned_presort(d, d[f"s_{n}"], d["group"], G, {"err": d["err"]}, K=K) for n in (a.main, a.comp)} for K in KS}
    # rare-event decision statistic: NDMI@0.1, standardized margin of the main head, B11 entries
    m = (d["band"] == 0) & ((d["nir"] + d["xhat"]) >= 0.05)
    gh = (d["nir"] - d["xhat"]) / np.maximum(d["nir"] + d["xhat"], 1e-6)
    gr = (d["nir"] - d["x"]) / np.maximum(d["nir"] + d["x"], 1e-6)
    sg = np.maximum(2 * np.abs(d["nir"]) / np.maximum(d["nir"] + d["xhat"], 0.05) ** 2 * d[f"s_{a.main}"], 1e-9)
    conf, wrong = (np.abs(gh - 0.1) / sg)[m], ((gh > 0.1) != (gr > 0.1))[m]
    dex = dec_presort_exact(conf, wrong, d["group"][m])
    dbn = {K: dec_binned_pre(conf, wrong, d["group"][m], G, K) for K in KS}
    print(f"presorted {time.time() - t0:.0f}s", flush=True)
    res = dict(meta=dict(run=a.run, test=a.test, main=a.main, comp=a.comp, nboot=a.nboot, K=list(KS), n_groups=G,
                         cluster=cname, n_clusters=int(lab.max() + 1)), schemes={})
    for scheme in ("group", cname):
        rng = np.random.default_rng(11 if scheme == "group" else 12)
        Kc = G if scheme == "group" else lab.max() + 1
        rows = []
        for i in range(a.nboot + 1):
            if i == 0:
                w = np.ones(G)
            else:
                cnt = np.bincount(rng.integers(0, Kc, Kc), minlength=Kc).astype(float)
                w = cnt if scheme == "group" else cnt[lab]
            row = {"exact": dict(stats(exact_curve(ex[a.main], w), exact_curve(ex[a.comp], w)), dec95=dec_exact(dex, w))}
            for K in KS:
                row[K] = dict(stats(binned_curve(bn[K][a.main], w, "err"), binned_curve(bn[K][a.comp], w, "err")),
                              dec95=dec_binned(dbn[K], w))
            rows.append(row)
        out = {}
        for k in rows[0]["exact"]:
            ex_v = np.array([r["exact"][k] for r in rows])
            o = dict(exact_point=float(ex_v[0]), exact_ci=[float(np.percentile(ex_v[1:], 2.5)), float(np.percentile(ex_v[1:], 97.5))])
            for K in KS:
                b_v = np.array([r[K][k] for r in rows])
                dif = np.abs(b_v - ex_v)
                o[f"K{K}"] = dict(point=float(b_v[0]), ci=[float(np.percentile(b_v[1:], 2.5)), float(np.percentile(b_v[1:], 97.5))],
                                  max_abs_diff=float(dif.max()), mean_abs_diff=float(dif.mean()),
                                  max_rel_diff=float((dif / np.maximum(np.abs(ex_v), 1e-12)).max()))
            out[k] = o
        res["schemes"][scheme] = out
        print(scheme, {k: (round(v["exact_point"], 6), [round(x, 6) for x in v["exact_ci"]],
                           {K: round(v[f"K{K}"]["max_abs_diff"], 7) for K in KS}) for k, v in out.items()}, flush=True)
    fn = f"{ROOT}/runs/{a.run}/binnedval_{a.test}.json"
    json.dump(res, open(fn, "w"), indent=1)
    print("wrote", fn, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
