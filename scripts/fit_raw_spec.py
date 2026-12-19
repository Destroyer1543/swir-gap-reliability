"""Fit the frozen untrained-score specification on an independent split (review round 4, RESEARCH.md §1.4g).

Floors and fill values for raw_dis / raw_var / raw_rm / raw_audit, and the low-capacity fitted mapping raw_fit, are fitted
on the dev dump only and then used unchanged for calibration and test (conformal_detail.py, spatial_boot.py,
modis_tileboot.py via --raw_spec).
usage: fit_raw_spec.py RUN DEV_TAG     (writes runs/RUN/raw_spec_DEV_TAG.json)
"""
import json, sys
import numpy as np
from evirest.evaluation.metrics import load_dump, fit_raw_spec, raw_scales, RAW_BASE
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json

ROOT = "/root/sate"


def main():
    run, tag = sys.argv[1], sys.argv[2]
    d = load_dump(f"{ROOT}/runs/{run}/dump_{tag}.npz")
    spec = fit_raw_spec(d)
    heads = [h for h in RAW_BASE + ("raw_fit",) if any(k.startswith(h + "|") for k in spec)]
    counts = raw_scales(d, heads, spec)
    err = np.abs(d["xhat"] - d["x"]).astype(np.float64)
    fit_r2 = {}
    if "raw_fit" in heads:  # in-sample fit quality of the low-capacity mapping on dev (log |error|)
        y = np.log(err + 1e-4)
        for b in (0, 1):
            m = d["band"] == b
            r = y[m] - np.log(d["s_raw_fit"][m])
            fit_r2[f"B{11 + b}"] = float(1 - r.var() / y[m].var())
    out = dict(run=run, fit_tag=tag, n_entries=int(len(err)), n_groups=int(len(np.unique(d["group"]))), spec=spec,
               counts_on_fit_split=counts, raw_fit_r2_log_error=fit_r2)
    fn = f"{ROOT}/runs/{run}/raw_spec_{tag}.json"
    json.dump(out, open(fn, "w"), indent=1)
    print(json.dumps(dict(spec=spec, r2=fit_r2), indent=1))
    print("wrote", fn)


if __name__ == "__main__":
    main()
