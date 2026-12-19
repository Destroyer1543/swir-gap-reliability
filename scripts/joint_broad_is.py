"""Cluster-equal interval score of the broad-mask joint network vs BROAD heads on identical entries (RESEARCH.md §1.4k K3), with the
calibration, weighting and contrasts of reference_is.py.
usage: joint_broad_is.py EV_RUN TEST_TAG [TEST_TAG ...]   (writes runs/ev3_joint_broad/refis2_<test>_vs_<ev>.json)
"""
import json, os, sys
import numpy as np
from evirest.evaluation.metrics import load_dump
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json

ROOT = "/root/sate"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from raw_gbm import prep  # noqa: E402
from reference_is import run_unit  # noqa: E402
HEADS = ["evid_rm", "evid", "feat", "feat_tta", "joint"]


def load(ev, tag):
    E = prep(load_dump(f"{ROOT}/runs/{ev}/dump_{tag}.npz"))
    J = load_dump(f"{ROOT}/runs/ev3_joint_broad/dump_{tag}.npz")
    for k in ("chip", "rep", "band", "r", "c"):
        assert np.array_equal(J[k], E[k]), f"{tag}: entries differ in {k}"
    E["s_joint"], E["err_joint"] = J["s_joint"].astype(np.float64), np.abs(J["xhat"] - J["x"]).astype(np.float64)
    return E


def main():
    ev, tests = sys.argv[1], sys.argv[2:]
    c = load(ev, "cal_broad")
    for tag in tests:
        t = load(ev, tag)
        res = dict(ev=ev, cal="cal_broad", test=tag, cluster=run_unit(c, t, HEADS, "cluster"))
        json.dump(res, open(f"{ROOT}/runs/ev3_joint_broad/refis2_{tag}_vs_{ev}.json", "w"), indent=1)
        print(tag, ev, {h: round(1e3 * v["is_ce"]["mean"], 1) for h, v in res["cluster"]["heads"].items()},
              {h: [round(1e3 * v[k], 1) for k in ("est", "lo", "hi")] for h, v in res["cluster"]["minus_evid_rm"].items()}, flush=True)


if __name__ == "__main__":
    main()
