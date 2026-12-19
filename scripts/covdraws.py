"""Coverage, width and interval score averaged over R independent draws of the one-unit-per-group calibration
and test units (pixel-90 and block-90). The conformal guarantee is in expectation over calibration draws;
a single draw of n=320 units has realized-coverage SD of about 0.015-0.02.
usage: covdraws.py RUN CAL_TAG TEST_TAG HEADS [R] [--abstain]"""
import sys, json
import numpy as np
from evirest.evaluation.metrics import (load_dump, sample_units, unit_scores, conformal_q, interval_score,
                                        support_mask, subset)
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

args = [x for x in sys.argv[1:] if not x.startswith("--")]
run, cal_tag, test_tag = args[:3]
heads = args[3].split(",")
R = int(args[4]) if len(args) > 4 else 50
c = load_dump(f"/root/sate/runs/{run}/dump_{cal_tag}.npz")
t = load_dump(f"/root/sate/runs/{run}/dump_{test_tag}.npz")
if "--abstain" in sys.argv:
    c, t = subset(c, support_mask(c)), subset(t, support_mask(t))
for d in (c, t):
    d["err"] = np.abs(d["xhat"] - d["x"])
    if "ens_std" in d:
        d["s_ens"] = d["ens_std"] + 1e-4
res = {h: {k: [] for k in ("px", "blk", "px_w", "blk_w", "px_is")} for h in heads}
for r in range(R):
    for kind in ("pixel", "block"):
        cu, _ = sample_units(c, kind, seed=1000 + r)
        tu, tg = sample_units(t, kind, seed=5000 + r, per_group=5)
        for h in heads:
            q = conformal_q(unit_scores(c["err"], c[f"s_{h}"], cu), 0.1)
            cov = unit_scores(t["err"], t[f"s_{h}"], tu) <= q
            g = np.unique(tg)
            gc = np.array([cov[tg == k].mean() for k in g])
            key = "px" if kind == "pixel" else "blk"
            res[h][key].append(gc.mean())
            res[h][key + "_w"].append(float(np.mean(2 * q * t[f"s_{h}"])))
            if kind == "pixel":
                m, y, s = t["xhat"], t["x"], t[f"s_{h}"]
                res[h]["px_is"].append(float(np.mean(interval_score(m - q * s, m + q * s, y, 0.1))))
out = {h: {f"{k}_mean": float(np.mean(v)) for k, v in d.items()} | {f"{k}_sd": float(np.std(v)) for k, v in d.items()}
       for h, d in res.items()}
print(run, test_tag, json.dumps({h: {k: round(x, 4) for k, x in d.items() if k.endswith("_mean")} for h, d in out.items()}))
json.dump(out, open(f"/root/sate/runs/{run}/covdraws_{test_tag}_cal{cal_tag}.json", "w"), indent=1)
