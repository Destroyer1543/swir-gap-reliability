"""Review minor items: (4) absolute vs relative reconstruction error by reference reflectance level;
(6) F1 abstention precision: error and frozen-calibrator coverage of abstained vs supported entries.
usage: minor_checks.py"""
import json
import numpy as np
from evirest.evaluation.metrics import load_dump, support_mask, conformal_q, sample_units, unit_scores

import os
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)
R = "/root/sate/runs/" + os.environ.get("EVIREST_MAIN_RUN", "ev_main")
out = {}
# (4) error by reflectance tercile (per band, test PRIMARY)
d = load_dump(f"{R}/dump_test_primary.npz")
err = np.abs(d["xhat"] - d["x"])
lev = {}
for b, nm in ((0, "B11"), (1, "B12")):
    m = d["band"] == b
    x, e = d["x"][m], err[m]
    q = np.quantile(x, [1 / 3, 2 / 3])
    lev[nm] = {}
    for lab, sel in (("low", x < q[0]), ("medium", (x >= q[0]) & (x < q[1])), ("high", x >= q[1])):
        lev[nm][lab] = dict(refl_range=[float(x[sel].min()), float(x[sel].max())], refl_median=float(np.median(x[sel])),
                            mae=float(e[sel].mean()), rel_mae=float(np.mean(e[sel] / np.maximum(x[sel], 1e-3))),
                            median_rel=float(np.median(e[sel] / np.maximum(x[sel], 1e-3))))
out["error_by_reflectance"] = lev
# (6) abstention precision on all-guidance removal (frozen PRIMARY pixel calibrator, 50 cal draws)
c = load_dump(f"{R}/dump_cal_primary.npz")
c["err"] = np.abs(c["xhat"] - c["x"])
ab = {}
for tag in ("test_drop_0-1-2-3-4-5-6", "test_drop_0-1-2-3-4-5"):
    t = load_dump(f"{R}/dump_{tag}.npz")
    t["err"] = np.abs(t["xhat"] - t["x"])
    sup = support_mask(t)
    r = dict(abstain_rate=float(1 - sup.mean()), mae_supported=float(t["err"][sup].mean()) if sup.any() else None,
             mae_abstained=float(t["err"][~sup].mean()) if (~sup).any() else None)
    for h in ("feat", "evid_rm"):
        cov_s, cov_a = [], []
        for k in range(50):
            cu, _ = sample_units(c, "pixel", seed=1000 + k)
            q = conformal_q(unit_scores(c["err"], c[f"s_{h}"], cu), 0.1)
            inside = t["err"] <= q * t[f"s_{h}"]
            cov_s.append(inside[sup].mean() if sup.any() else np.nan)
            cov_a.append(inside[~sup].mean() if (~sup).any() else np.nan)
        r[f"cov90_supported_{h}"] = float(np.nanmean(cov_s))
        r[f"cov90_abstained_{h}"] = float(np.nanmean(cov_a))
    ab[tag] = r
out["abstention_precision"] = ab
print(json.dumps(out, indent=1))
json.dump(out, open(f"{R}/minor_checks.json", "w"), indent=1)
