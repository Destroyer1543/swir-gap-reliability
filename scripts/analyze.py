"""Main reliability analysis: selective risk, conformal calibration, index transfer, bootstrap.

usage: analyze.py --run EVALRUN --test TAG --cal TAG [--ref feat] [--out name]
"""
import argparse, json, os
import numpy as np
import pandas as pd

from evirest.evaluation.metrics import (BANDS_PRESENT, load_dump, risk_curve, aurc, calibrate_and_test, RET, RET_REPORT, nd,
                                        support_mask, subset)
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEN_MIN = 0.05


def prepare(d):
    d["err"] = np.abs(d["xhat"] - d["x"])
    # index (B8A-based NDMI for B11 entries, NBR for B12 entries)
    den_ref = d["nir"] + d["x"]
    den_hat = d["nir"] + d["xhat"]
    d["elig"] = (den_ref >= DEN_MIN) & (den_hat >= DEN_MIN)
    with np.errstate(divide="ignore", invalid="ignore"):
        d["g_ref"] = nd(d["nir"], d["x"])
        d["g_hat"] = nd(d["nir"], d["xhat"])
    d["gerr"] = np.where(d["elig"], np.abs(d["g_hat"] - d["g_ref"]), np.nan)
    return d


def scores_of(d):
    s = {k[2:]: d[k] for k in d if k.startswith("s_")}
    if "ens_std" in d:
        s["ens"] = d["ens_std"] + 1e-4
    s["random"] = np.random.default_rng(123).random(len(d["x"]))
    s["oracle"] = d["err"]
    return s


def index_scale(d, s):
    """First-order sensitivity of ND(n, swir) to swir error: 2|n|/(n+s)^2 * scale."""
    den = np.maximum(d["nir"] + d["xhat"], DEN_MIN)
    return 2 * np.abs(d["nir"]) / den ** 2 * s


def per_band_curve(d, err, score, idx=None):
    curves = []
    for b in BANDS_PRESENT(d):
        m = d["band"] == b
        if idx is not None:
            m = m[idx]
            e, s = err[idx][m], score[idx][m]
        else:
            e, s = err[m], score[m]
        ok = ~np.isnan(e)
        curves.append(risk_curve(e[ok], s[ok]))
    return np.mean(curves, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--cal", default=None)
    ap.add_argument("--ref", default="feat", help="baseline head for paired comparisons")
    ap.add_argument("--main", default="evid")
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--abstain", action="store_true", help="F1: drop support-failure entries (same set for all heads)")
    ap.add_argument("--selective_only", action="store_true",
                    help="recompute only point/selective blocks of an existing report (keeps paired/conformal)")
    a = ap.parse_args()
    rdir = os.path.join(ROOT, "runs", a.run)
    d = prepare(load_dump(os.path.join(rdir, f"dump_{a.test}.npz")))
    abst = None
    if a.abstain:
        sm = support_mask(d)
        g = d["group"]
        abst = dict(entry_rate=float(1 - sm.mean()),
                    group_mean_rate=float(np.mean([1 - sm[g == k].mean() for k in np.unique(g)])))
        print("abstention", abst, flush=True)
        if sm.sum() == 0:
            json.dump(dict(test=a.test, abstention=abst, note="all entries unsupported"),
                      open(os.path.join(rdir, (a.out or f"report_{a.test}") + ".json"), "w"), indent=1)
            print("all entries unsupported -> abstain everywhere"); return
        d = subset(d, sm)
    S = scores_of(d)
    names = [n for n in S if n not in ("random", "oracle")] + ["random", "oracle"]
    report = dict(test=a.test, n_entries=int(len(d["x"])), n_groups=int(len(np.unique(d["group"]))), abstention=abst)
    # point accuracy of all predictors on hidden entries (equal-weight bands)
    acc = {}
    for k in ["xhat", "local", "ridge", "lin", "harm", "ens_mean"]:
        if k in d and len(d[k]) == len(d["x"]):
            e = np.abs(d[k] - d["x"])
            acc[k] = dict(mae=float(np.mean([e[d["band"] == b].mean() for b in BANDS_PRESENT(d)])),
                          rmse=float(np.mean([np.sqrt((e[d["band"] == b] ** 2).mean()) for b in BANDS_PRESENT(d)])),
                          bias=float(np.mean([(d[k] - d["x"])[d["band"] == b].mean() for b in BANDS_PRESENT(d)])))
    report["point"] = acc
    # selective risk (reflectance and index)
    sel = {}
    for n in names:
        c = per_band_curve(d, d["err"], S[n])
        gs = index_scale(d, S[n]) if n not in ("random", "oracle") else (S[n] if n == "random" else d["gerr"])
        cg = per_band_curve(d, d["gerr"], np.nan_to_num(gs, nan=0.0))
        sel[n] = dict(aurc=aurc(c), aurc_index=aurc(cg),
                      **{f"mae@{int(r * 100)}": float(c[np.argmin(np.abs(RET - r))]) for r in RET_REPORT},
                      **{f"gmae@{int(r * 100)}": float(cg[np.argmin(np.abs(RET - r))]) for r in RET_REPORT})
    report["selective"] = sel
    if a.selective_only:
        out = a.out or f"report_{a.test}"
        old = json.load(open(os.path.join(rdir, out + ".json")))
        old.update(point=acc, selective=sel, selective_fix="float64 cumulative error (2026-10-20)")
        report = old
    # paired cluster bootstrap over groups: presorted orders + group multiplicity weights (O(N) per draw)
    g = d["group"]
    ug, ginv = np.unique(g, return_inverse=True)
    pre = {}
    for n in names:
        if n == "oracle":
            continue
        pre[n] = []
        for b in BANDS_PRESENT(d):
            m = np.where(d["band"] == b)[0]
            rng = np.random.default_rng(0)
            perm = rng.permutation(len(m))
            o = m[perm[np.argsort(S[n][m][perm], kind="stable")]]
            pre[n].append((ginv[o], d["err"][o]))

    def curve_w(n, w):
        cs = []
        for gi, e in pre[n]:
            ww = w[gi]
            cw = np.cumsum(ww)
            ce = np.cumsum(ww * e)
            k = np.clip(np.searchsorted(cw, RET * cw[-1]), 0, len(cw) - 1)
            cs.append(ce[k] / cw[k])
        return np.mean(cs, 0)

    i80 = int(np.argmin(np.abs(RET - 0.8)))
    if a.main in S and not a.selective_only:
        rngb = np.random.default_rng(1)
        boots = []
        for bi in range(a.nboot + 1):
            w = np.ones(len(ug)) if bi == 0 else np.bincount(rngb.integers(0, len(ug), len(ug)), minlength=len(ug)).astype(float)
            cm = curve_w(a.main, w)
            row = {}
            for n in pre:
                if n == a.main:
                    continue
                cn = curve_w(n, w)
                row[f"daurc_{n}"] = aurc(cn) - aurc(cm)
                row[f"rel_mae80_{n}"] = (cn[i80] - cm[i80]) / cn[i80]
            boots.append(row)
        report["paired"] = {k: dict(est=boots[0][k], lo=float(np.percentile([b_[k] for b_ in boots[1:]], 2.5)),
                                    hi=float(np.percentile([b_[k] for b_ in boots[1:]], 97.5)),
                                    p_le0=float(np.mean([b_[k] <= 0 for b_ in boots[1:]])),
                                    se=float(np.std([b_[k] for b_ in boots[1:]], ddof=1)))
                            for k in boots[0]}
    # conformal
    if a.cal and not a.selective_only:
        c = prepare(load_dump(os.path.join(rdir, f"dump_{a.cal}.npz")))
        if a.abstain:
            c = subset(c, support_mask(c))
        Sc = scores_of(c)
        conf = {}
        for n in names:
            if n in ("random", "oracle"):
                continue
            c["_s"], d["_s"] = Sc[n], S[n]
            conf[n] = calibrate_and_test(c, d, "_s")
        report["conformal"] = conf
    out = a.out or f"report_{a.test}"
    json.dump(report, open(os.path.join(rdir, out + ".json"), "w"), indent=1, default=float)
    # markdown
    lines = [f"## {a.run} / {a.test}  (entries {report['n_entries']}, groups {report['n_groups']})", "",
             "| predictor | MAE | RMSE | bias |", "|---|---|---|---|"]
    for k, v in acc.items():
        lines.append(f"| {k} | {v['mae']:.5f} | {v['rmse']:.5f} | {v['bias']:+.5f} |")
    lines += ["", "| score | AURC0.5 | MAE@95 | MAE@90 | MAE@80 | MAE@50 | idx AURC | idx MAE@80 |",
              "|---|---|---|---|---|---|---|---|"]
    for n in names:
        v = sel[n]
        lines.append(f"| {n} | {v['aurc']:.5f} | {v['mae@95']:.5f} | {v['mae@90']:.5f} | {v['mae@80']:.5f} | "
                     f"{v['mae@50']:.5f} | {v['aurc_index']:.5f} | {v['gmae@80']:.5f} |")
    if "paired" in report:
        lines += ["", f"Paired vs `{a.main}` (cluster bootstrap over groups; >0 favours {a.main})", "",
                  "| other | dAURC [95% CI] | rel. MAE@80 reduction [95% CI] |", "|---|---|---|"]
        for n in names:
            if n in (a.main, "oracle") or f"daurc_{n}" not in report["paired"]:
                continue
            p, q = report["paired"][f"daurc_{n}"], report["paired"][f"rel_mae80_{n}"]
            lines.append(f"| {n} | {p['est']:.6f} [{p['lo']:.6f}, {p['hi']:.6f}] | "
                         f"{100 * q['est']:.1f}% [{100 * q['lo']:.1f}, {100 * q['hi']:.1f}] |")
    if "conformal" in report:
        lines += ["", "| score | blk90 cov | blk90 width | blk95 cov | blk95 width | px90 cov | px90 width | px90 IS | px95 cov | px95 width |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for n, r in report["conformal"].items():
            lines.append(f"| {n} | {r['block_90']['coverage']:.3f} | {r['block_90']['width_mean']:.4f} | "
                         f"{r['block_95']['coverage']:.3f} | {r['block_95']['width_mean']:.4f} | "
                         f"{r['pixel_90']['coverage']:.3f} | {r['pixel_90']['width_mean']:.4f} | "
                         f"{r['pixel_90']['interval_score']:.4f} | {r['pixel_95']['coverage']:.3f} | "
                         f"{r['pixel_95']['width_mean']:.4f} |")
    md = "\n".join(lines)
    open(os.path.join(rdir, out + ".md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
