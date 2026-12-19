"""Test-cluster bootstrap intervals for cluster-equal pixel-90 coverage levels (reference calibration), for the matched heads on
the Sentinel-2 test conditions: per-cluster coverage averaged over the 50 calibration draws, 2,000 cluster resamples.
usage: coverage_ci.py RUN CAL TEST [TEST ...]   (writes runs/RUN/covci_<test>.json)
"""
import json, os, sys
import numpy as np
from evirest.evaluation.metrics import load_dump
from evirest import provenance
provenance.track()
ROOT = "/root/sate"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from raw_gbm import prep  # noqa: E402
from factorial_contrasts import per_cluster  # noqa: E402
HEADS = ("feat", "feat_tta", "evid", "feat_rm", "evid_rm")

def main():
    run, cal, tests = sys.argv[1], sys.argv[2], sys.argv[3:]
    c = prep(load_dump(f"{ROOT}/runs/{run}/dump_{cal}.npz"))
    for tag in tests:
        t = prep(load_dump(f"{ROOT}/runs/{run}/dump_{tag}.npz"))
        out = {}
        rng = np.random.default_rng(11)
        for h in HEADS:
            m = per_cluster(c, t, h).mean(0)
            C = len(m); W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(2000)]).astype(float)
            bs = (W @ m) / W.sum(1)
            out[h] = dict(mean=float(m.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n_clusters=int(C))
        json.dump(dict(run=run, cal=cal, test=tag, heads=out), open(f"{ROOT}/runs/{run}/covci_{tag}.json", "w"), indent=1)
        print(tag, {h: (round(v["mean"], 3), round((v["hi"] - v["lo"]) / 2, 3)) for h, v in out.items()}, flush=True)

if __name__ == "__main__":
    main()
