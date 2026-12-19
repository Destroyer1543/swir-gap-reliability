"""Region-mean index estimators under SWIR gaps (review item 6).

Region = central 128x128 of a (chip, rep). Population U = valid pixels with reference denominator >= DEN_MIN; the
target is the mean reference index over U (NDMI = ND(B8A,B11), NBR = ND(B8A,B12)). Estimators:
  cc        complete-case mean over observed pixels
  ps        post-stratified complete case: strata = quintiles of guidance NDVI over U (always observed);
            per-stratum observed means weighted by stratum shares in U (collapsed to cc if a stratum is empty)
  greg      regression-assisted (model-assisted survey estimator): OLS of the observed index on standardized
            guidance bands, observed values kept, hidden pixels predicted
  rec       observed + every U-Net reconstruction
  sel_<s>_<r>    observed + reconstructions accepted by score s at retention r (threshold fixed on CAL)
  selps_<s>_<r>  as sel, then post-stratified (rejected pixels treated as missing)
Errors per region; group-equal bias / MAE / RMSE with group-bootstrap CIs; MAE ratios vs rec; strata by gap
fraction and dominant surface class. Product-referenced agreement only (not field validation).
usage: downstream2.py RUN TEST_TAG CAL_TAG [--scores feat,evid_rm] [--split test]
"""
import argparse, json
import numpy as np
import pandas as pd
from evirest.evaluation.metrics import load_dump, nd
from evirest.data.dataset import ChipStore
from evirest.config import SWIR, NIR, RED, GUIDE
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = "/root/sate"
DEN_MIN = 0.05
RETS = (0.5, 0.8, 0.95)


def index_scale(nir, xhat, s):
    den = np.maximum(nir + xhat, DEN_MIN)
    return 2 * np.abs(nir) / den ** 2 * s


def strata_codes(ndvi, k=5):
    q = np.quantile(ndvi, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(q, ndvi)


def ps_mean(y, obs, strat, k=5):
    tot, w = 0.0, 0.0
    N = len(y)
    for h in range(k):
        m = strat == h
        if not m.any():
            continue
        mo = m & obs
        if mo.any():
            tot += m.sum() / N * y[mo].mean()
            w += m.sum() / N
    return tot / w if w > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("test")
    ap.add_argument("cal")
    ap.add_argument("--scores", default="feat,evid_rm")
    ap.add_argument("--split", default="test")
    ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    scores = a.scores.split(",")
    keys = ("chip", "rep", "band", "r", "c", "x", "xhat", "nir")
    c = load_dump(f"{ROOT}/runs/{a.run}/dump_{a.cal}.npz")
    thr = {}
    for s in scores:
        sg = index_scale(c["nir"], c["xhat"], c[f"s_{s}"])
        ok = (c["nir"] + c["x"]) >= DEN_MIN
        for r in RETS:
            thr[(s, r)] = float(np.quantile(sg[ok], r))
    del c
    d = load_dump(f"{ROOT}/runs/{a.run}/dump_{a.test}.npz")
    d = {k: v for k, v in d.items() if k in keys or k in ("_chips",) or k in [f"s_{s}" for s in scores]}
    st = ChipStore([a.split])
    sk = st.df.group_id + "|" + st.df.date_idx.astype(str) + "|" + st.df.quad.astype(str)
    pos = dict(zip(sk, range(len(sk))))
    ch = d["_chips"]
    rows_of_chip = np.array([pos[k] for k in ch.group_id + "|" + ch.date_idx.astype(str) + "|" + ch.quad.astype(str)])
    cr = d["chip"].astype(np.int64) * 16 + d["rep"]
    order = np.argsort(cr, kind="stable")
    ucr, start = np.unique(cr[order], return_index=True)
    end = np.r_[start[1:], len(order)]
    recs = []
    for k, (u, s0, s1) in enumerate(zip(ucr, start, end)):
        idx = order[s0:s1]
        ci, rep = divmod(int(u), 16)
        row = rows_of_chip[ci]
        X = np.asarray(st.X[row])[:, 64:192, 64:192].astype(np.float64)
        V = np.asarray(st.V[row])[64:192, 64:192]
        S = np.asarray(st.S[row])[64:192, 64:192]
        nir = X[NIR]
        ndvi = nd(nir, X[RED])
        gz = X[GUIDE].reshape(len(GUIDE), -1).T
        for bi, name in ((0, "ndmi"), (1, "nbr")):
            e = idx[d["band"][idx] == bi]
            if len(e) == 0:
                continue
            hid = np.zeros((128, 128), bool)
            hid[d["r"][e], d["c"][e]] = True
            sw = X[SWIR[bi]]
            den = nir + sw
            U = V & (den >= DEN_MIN)
            if U.sum() < 50:
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                yref = nd(nir, sw)
            xh = np.zeros((128, 128))
            xh[d["r"][e], d["c"][e]] = d["xhat"][e]
            with np.errstate(divide="ignore", invalid="ignore"):
                yhat = np.where(nir + xh >= DEN_MIN, nd(nir, xh), np.nan)
            Uf = U.ravel()
            y, yh = yref.ravel()[Uf], yhat.ravel()[Uf]
            hd = hid.ravel()[Uf]
            obs = ~hd
            usable = hd & ~np.isnan(yh)  # deployable: prediction-side eligibility
            strat = strata_codes(ndvi.ravel()[Uf])
            truth = y.mean()
            r = dict(cr=int(u), chip=ci, index=name, n=int(len(y)), hid_frac=float(hd.mean()),
                     surface="vegetation" if np.mean(S[U] == 4) >= 0.5 else ("bare" if np.mean(S[U] == 5) >= 0.5 else "mixed"),
                     truth=truth)
            r["cc"] = y[obs].mean() if obs.any() else np.nan
            r["ps"] = ps_mean(y, obs, strat)
            G = gz[Uf]
            G = (G - G.mean(0)) / (G.std(0) + 1e-6)
            A = np.c_[np.ones(len(G)), G]
            if obs.sum() >= 20:
                beta, *_ = np.linalg.lstsq(A[obs], y[obs], rcond=None)
                yg = np.where(obs, y, A @ beta)
                r["greg"] = yg.mean()
            else:
                r["greg"] = np.nan
            yr = np.where(usable, yh, y)  # observed kept; hidden replaced by reconstruction
            keep = obs | usable
            r["rec"] = yr[keep].mean()
            sc_full = {s: np.zeros(len(y)) for s in scores}
            for s in scores:
                m = np.zeros((128, 128))
                m[d["r"][e], d["c"][e]] = d[f"s_{s}"][e]
                sg = index_scale(nir.ravel()[Uf], xh.ravel()[Uf], m.ravel()[Uf])
                for rt in RETS:
                    acc = usable & (sg <= thr[(s, rt)])
                    kk = obs | acc
                    r[f"sel_{s}_{int(100 * rt)}"] = yr[kk].mean()
                    r[f"selps_{s}_{int(100 * rt)}"] = ps_mean(yr, kk, strat)
                    r[f"acc_{s}_{int(100 * rt)}"] = acc.sum() / max(usable.sum(), 1)
            recs.append(r)
        if k % 2000 == 0:
            print(k, len(ucr), flush=True)
    R = pd.DataFrame(recs)
    R["group"] = ch.group_id.values[R.chip.values]
    est = [c_ for c_ in R.columns if c_ in ("cc", "ps", "greg", "rec") or c_.startswith("sel")]
    out = {}
    rng = np.random.default_rng(3)
    for name, Ri in R.groupby("index"):
        gcodes, gu = pd.factorize(Ri.group)
        G_ = len(gu)
        E = {e_: (Ri[e_] - Ri.truth).values for e_ in est}
        def stats(w):
            res = {}
            for e_, v in E.items():
                ok = ~np.isnan(v)
                ww = w[gcodes[ok]]
                # group-equal: each group's regions averaged, groups weighted by multiplicity
                gs = np.bincount(gcodes[ok], weights=np.abs(v[ok]), minlength=G_)
                gb = np.bincount(gcodes[ok], weights=v[ok], minlength=G_)
                gq = np.bincount(gcodes[ok], weights=v[ok] ** 2, minlength=G_)
                gn = np.bincount(gcodes[ok], minlength=G_)
                gm = gn > 0
                wg = w[gm]
                res[e_] = (np.sum(wg * gs[gm] / gn[gm]) / wg.sum(), np.sum(wg * gb[gm] / gn[gm]) / wg.sum(),
                           np.sqrt(np.sum(wg * gq[gm] / gn[gm]) / wg.sum()))
            return res
        p = stats(np.ones(G_))
        boots = [stats(np.bincount(rng.integers(0, G_, G_), minlength=G_).astype(float)) for _ in range(a.nboot)]
        o = {}
        for e_ in est:
            mae_b = np.array([b[e_][0] for b in boots])
            bias_b = np.array([b[e_][1] for b in boots])
            ratio_b = np.array([b[e_][0] / b["rec"][0] for b in boots])
            o[e_] = dict(mae=p[e_][0], mae_ci=np.percentile(mae_b, [2.5, 97.5]).tolist(), bias=p[e_][1],
                         bias_ci=np.percentile(bias_b, [2.5, 97.5]).tolist(), rmse=p[e_][2],
                         mae_ratio_vs_rec=p[e_][0] / p["rec"][0], ratio_ci=np.percentile(ratio_b, [2.5, 97.5]).tolist())
        for s in scores:
            for rt in RETS:
                o[f"sel_{s}_{int(100 * rt)}"]["accept_frac"] = float(Ri[f"acc_{s}_{int(100 * rt)}"].mean())
        # strata (point estimates): gap fraction quartiles, surface class
        Ri = Ri.assign(gapq=pd.qcut(Ri.hid_frac, 4, labels=False, duplicates="drop"))
        strata = {}
        for col in ("gapq", "surface"):
            strata[col] = {}
            for val, Rs in Ri.groupby(col):
                strata[col][str(val)] = dict(n_regions=int(len(Rs)), hid_frac_mean=float(Rs.hid_frac.mean()),
                                             **{e_: dict(mae=float(np.nanmean(np.abs(Rs[e_] - Rs.truth))),
                                                         bias=float(np.nanmean(Rs[e_] - Rs.truth))) for e_ in est})
        out[name] = dict(n_regions=int(len(Ri)), n_groups=int(G_), hid_frac_mean=float(Ri.hid_frac.mean()),
                         estimators=o, strata=strata)
        print(name, {e_: (round(1e4 * o[e_]["mae"], 2), round(1e4 * o[e_]["bias"], 2)) for e_ in est}, flush=True)
    fn = f"{ROOT}/runs/{a.run}/downstream2_{a.test}.json"
    json.dump(dict(meta=dict(run=a.run, test=a.test, cal=a.cal, thresholds={f"{k[0]}@{k[1]}": v for k, v in thr.items()},
                             units="index units"), result=out), open(fn, "w"), indent=1, default=float)
    print("wrote", fn)


if __name__ == "__main__":
    main()
