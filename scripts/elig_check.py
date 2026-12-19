"""Index eligibility: reference side (NIR + true SWIR >= 0.05) vs prediction side (NIR + reconstructed SWIR >= 0.05).

Region estimands (decision_region.py, downstream2.py) are defined over reference-eligible pixels; the decision rule
(decision2.py) uses prediction-only eligibility. Reports, per condition and index, the share of hidden entries where the
two definitions disagree, and the share of valid region pixels excluded by the reference definition (review round 4,
RESEARCH.md §1.4g R4-5).
usage: elig_check.py RUN TAG [TAG ...]   (writes runs/RUN/elig_check.json)
"""
import json, sys
import numpy as np
from evirest.evaluation.metrics import load_dump
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json

ROOT = "/root/sate"
DEN_MIN = 0.05


def main():
    run, tags = sys.argv[1], sys.argv[2:]
    out = {}
    for t in tags:
        d = load_dump(f"{ROOT}/runs/{run}/dump_{t}.npz")
        r = {}
        for b, ix in ((0, "ndmi"), (1, "nbr")):
            m = d["band"] == b
            if not m.any():
                continue
            ref = (d["nir"][m] + d["x"][m]) >= DEN_MIN
            pred = (d["nir"][m] + d["xhat"][m]) >= DEN_MIN
            nv = d["summ_n_valid"].astype(float).sum()
            ne = d[f"summ_n_elig_g{b + 1}"].astype(float).sum()
            r[ix] = dict(n_hidden=int(m.sum()), ref_eligible=float(ref.mean()), pred_eligible=float(pred.mean()),
                         disagree=float((ref != pred).mean()), ref_only=float((ref & ~pred).mean()),
                         pred_only=float((~ref & pred).mean()), region_valid_excluded_by_ref=float(1 - ne / nv))
        out[t] = r
        print(t, {k: (round(100 * v["disagree"], 4), round(100 * v["region_valid_excluded_by_ref"], 3)) for k, v in r.items()},
              flush=True)
    json.dump(out, open(f"{ROOT}/runs/{run}/elig_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
