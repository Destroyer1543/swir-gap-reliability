"""Stratified diagnostics: point accuracy and within-stratum reliability by gap geometry,
band set, land cover (SCL), continent; and the equal-geometry/different-evidence test."""
import argparse, json, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from evirest.evaluation.metrics import load_dump, risk_curve, aurc
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAM = {0: "isolated", 1: "stripes", 2: "bursts", 3: "block2d", 4: "wholeband", 5: "slc", 6: "pseudo"}
BS = {0: "b11", 1: "b12", 2: "same", 3: "displaced"}
SCL = {2: "dark", 4: "vegetation", 5: "bare", 6: "water", 7: "unclassified"}


def stratum_stats(d, m, heads, preds):
    e = d["err"][m]
    row = dict(n=int(m.sum()), groups=int(len(np.unique(d["group"][m]))))
    for p in preds:
        row[f"mae_{p}"] = float(np.abs(d[p][m] - d["x"][m]).mean())
    for h in heads:
        s = d[f"s_{h}"][m]
        row[f"aurc_{h}"] = aurc(risk_curve(e, s)) if len(e) > 50 else np.nan
        row[f"rho_{h}"] = float(spearmanr(s, e).statistic) if len(e) > 50 else np.nan
    row["aurc_oracle"] = aurc(risk_curve(e, e)) if len(e) > 50 else np.nan
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--test", required=True)
    a = ap.parse_args()
    rdir = os.path.join(ROOT, "runs", a.run)
    d = load_dump(os.path.join(rdir, f"dump_{a.test}.npz"))
    d["err"] = np.abs(d["xhat"] - d["x"])
    heads = [k[2:] for k in d if k.startswith("s_")]
    preds = [p for p in ["xhat", "local", "ridge", "lin", "harm", "ens_mean"] if p in d and len(d[p]) == len(d["x"])]
    chips = d["_chips"]
    cont = chips.continent.values[d["chip"]]
    tables = {}
    strata = {
        "family_width": [((f, w), (d["family"] == f) & (d["width"] == w))
                         for f in np.unique(d["family"]) for w in np.unique(d["width"][d["family"] == f])],
        "bandset": [(BS[b], d["bandset"] == b) for b in np.unique(d["bandset"])],
        "band": [(["B11", "B12"][b], d["band"] == b) for b in (0, 1)],
        "landcover": [(SCL.get(c, str(c)), d["scl"] == c) for c in np.unique(d["scl"])],
        "continent": [(c, cont == c) for c in np.unique(cont)],
        "dist": [(f"{lo}-{hi}px", (np.expm1(d["log_dist"]) >= lo) & (np.expm1(d["log_dist"]) < hi))
                 for lo, hi in [(0, 1.5), (1.5, 2.5), (2.5, 4.5), (4.5, 8.5), (8.5, 16.5), (16.5, 1e9)]],
    }
    for name, lst in strata.items():
        rows = []
        for key, m in lst:
            if m.sum() < 20:
                continue
            r = stratum_stats(d, m, heads, preds)
            r["stratum"] = str(key) if name != "family_width" else f"{FAM[key[0]]}/w{key[1]}"
            rows.append(r)
        tables[name] = pd.DataFrame(rows).set_index("stratum")
    # equal geometry, different evidence: within family/width/bandset strata, median split on audit error
    eq = []
    gkey = d["family"].astype(int) * 10000 + d["width"].astype(int) * 10 + d["bandset"].astype(int)
    for k in np.unique(gkey):
        m = gkey == k
        if m.sum() < 400:
            continue
        ev = d["ev_audit_med"][m]
        hi = ev > np.median(ev)
        e = d["err"][m]
        r = dict(stratum=f"{FAM[k // 10000]}/w{(k // 10) % 1000}/{BS[k % 10]}", n=int(m.sum()),
                 mae_weak=float(e[hi].mean()), mae_strong=float(e[~hi].mean()))
        for h in heads:
            s = d[f"s_{h}"][m]
            r[f"s_ratio_{h}"] = float(s[hi].mean() / s[~hi].mean())
        eq.append(r)
    tables["equal_geometry"] = pd.DataFrame(eq).set_index("stratum") if eq else pd.DataFrame()
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.precision", 5)
    out = {}
    for k, t in tables.items():
        print(f"\n=== {k}\n", t.to_string())
        out[k] = t.reset_index().to_dict("list")
    json.dump(out, open(os.path.join(rdir, f"strata_{a.test}.json"), "w"), default=float)


if __name__ == "__main__":
    main()
