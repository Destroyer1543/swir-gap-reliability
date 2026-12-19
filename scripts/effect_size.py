"""Practical effect sizes of evid_rm vs a comparator (review: argue operational usefulness, not significance).

(1) Equal-error retention gain: the comparator's MAE at 80% retention is the error budget; retention the main score
    reaches at that budget, minus 0.80 (percentage points more hidden pixels usable at the same error).
(2) Absolute MAE@80 difference in reflectance units.
(3) Index decisions: among retained entries (80%), share whose reconstructed NDMI (B11 entries) / NBR (B12) is on the
    wrong side of a threshold relative to the reference index (thresholds 0.0, 0.1, 0.2, 0.3).
Group bootstrap (1000) for all; equal-weight B11/B12 for (1)-(2).
usage: effect_size.py RUN TEST_TAG [--main evid_rm] [--comp feat]
"""
import argparse, json
import numpy as np
from evirest.evaluation.metrics import load_dump, nd, binned_presort, binned_curve
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = "/root/sate"
FINE = np.linspace(0.5, 1.0, 1001)
THR = (0.0, 0.1, 0.2, 0.3)
DEN_MIN = 0.05


def band_curves(pre, w, name):
    """per-band curves at FINE (list of 2) from binned presorts."""
    return [binned_curve([p], w, name, FINE) for p in pre]


def stats(pre, ginv, d, main, comp, w):
    cm = binned_curve(pre[main], w, "err", FINE)
    cc = binned_curve(pre[comp], w, "err", FINE)
    i80 = int(np.argmin(np.abs(FINE - 0.8)))
    budget = cc[i80]
    ok = np.where(cm <= budget)[0]
    r_star = FINE[ok[-1]] if len(ok) else np.nan
    out = dict(ret_gain_pp=100 * (r_star - 0.8), mae80_main=cm[i80], mae80_comp=budget, abs_diff=budget - cm[i80])
    for t in THR:
        for n, key in ((main, "main"), (comp, "comp")):
            cs = band_curves(pre[n], w, f"mis_{t}")
            out[f"mis{t}_{key}_ndmi"], out[f"mis{t}_{key}_nbr"] = cs[0][i80], cs[1][i80]
        out[f"mis{t}_rel_ndmi"] = (out[f"mis{t}_comp_ndmi"] - out[f"mis{t}_main_ndmi"]) / max(out[f"mis{t}_comp_ndmi"], 1e-12)
        out[f"mis{t}_rel_nbr"] = (out[f"mis{t}_comp_nbr"] - out[f"mis{t}_main_nbr"]) / max(out[f"mis{t}_comp_nbr"], 1e-12)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("test")
    ap.add_argument("--main", default="evid_rm")
    ap.add_argument("--comp", default="feat")
    ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    d = load_dump(f"{ROOT}/runs/{a.run}/dump_{a.test}.npz")
    d["err"] = np.abs(d["xhat"] - d["x"]).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        gr, gh = nd(d["nir"], d["x"]), nd(d["nir"], d["xhat"])
    elig = ((d["nir"] + d["x"]) >= DEN_MIN) & ((d["nir"] + d["xhat"]) >= DEN_MIN)
    for t in THR:  # misclassification indicator (ineligible entries count as 0: no index decision)
        d[f"mis_{t}"] = (elig & ((gr > t) != (gh > t))).astype(np.float64)
    ug, ginv = np.unique(d["group"], return_inverse=True)
    G = len(ug)
    vals = {"err": d["err"], **{f"mis_{t}": d[f"mis_{t}"] for t in THR}}
    pre = {n: binned_presort(d, d[f"s_{n}"], ginv, G, vals, K=4000) for n in (a.main, a.comp)}
    est = stats(pre, ginv, d, a.main, a.comp, np.ones(G))
    rng = np.random.default_rng(5)
    boots = [stats(pre, ginv, d, a.main, a.comp, np.bincount(rng.integers(0, G, G), minlength=G).astype(float))
             for _ in range(a.nboot)]
    res = {k: dict(est=float(v), lo=float(np.nanpercentile([b[k] for b in boots], 2.5)),
                   hi=float(np.nanpercentile([b[k] for b in boots], 97.5))) for k, v in est.items()}
    res["meta"] = dict(run=a.run, test=a.test, main=a.main, comp=a.comp, n_groups=G, n_entries=int(len(d["x"])),
                       mis_base_rate={str(t): float(d[f"mis_{t}"].mean()) for t in THR})
    print(a.test, {k: (round(v["est"], 5), round(v["lo"], 5), round(v["hi"], 5)) for k, v in res.items() if k != "meta" and not k.startswith("mis0.") or k in ("mis0.1_rel_ndmi", "mis0.1_rel_nbr")})
    json.dump(res, open(f"{ROOT}/runs/{a.run}/effect_{a.test}_{a.main}_vs_{a.comp}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
