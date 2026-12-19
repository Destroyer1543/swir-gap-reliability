"""Pixel-90 coverage (frozen PRIMARY calibrator q from the report) and MAE@80 per gap family/width
(main run: env EVIREST_MAIN_RUN, default ev_main)."""
import json
import numpy as np
from evirest.evaluation.metrics import load_dump, risk_curve, RET
import os
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)
RUN = os.environ.get("EVIREST_MAIN_RUN", "ev_main")

heads = ["geom", "feat", "feat_rm", "evid", "evid_rm"]
rows = []
i80 = int(np.argmin(np.abs(RET - 0.8)))
for tag in ["test_primary", "test_stress"]:
    d = load_dump(f"/root/sate/runs/{RUN}/dump_{tag}.npz")
    rep = json.load(open(f"/root/sate/runs/{RUN}/report_{tag}.json"))["conformal"]
    err = np.abs(d["xhat"] - d["x"])
    for fam, fname in [(1, "stripes"), (2, "bursts")]:
        for w in np.unique(d["width"][d["family"] == fam]):
            m = (d["family"] == fam) & (d["width"] == w)
            if m.sum() < 5000:
                continue
            r = dict(tag=tag, fam=fname, w=int(w), n=int(m.sum()), mae=float(err[m].mean()))
            for h in heads:
                s = d[f"s_{h}"][m]
                r[f"cov_{h}"] = float(np.mean(err[m] <= rep[h]["pixel_90"]["q"] * s))
                c = np.mean([risk_curve(err[m][d["band"][m] == b], s[d["band"][m] == b]) for b in (0, 1)], 0)
                r[f"m80_{h}"] = float(c[i80])
            rows.append(r)
json.dump(rows, open(f"/root/sate/runs/{RUN}/width_profile.json", "w"), indent=1)
for r in sorted(rows, key=lambda r: (r["fam"], r["w"])):
    print(r["fam"], r["w"], " ".join(f"{h}:{r['cov_' + h]:.3f}/{r['m80_' + h] * 1e3:.2f}" for h in heads))
