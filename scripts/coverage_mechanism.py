"""Why coverage holds or fails: error growth vs scale growth by gap depth (RESEARCH.md §1.4j J4, descriptive).

For each test condition and score: reference calibration quantile q (cluster units, mean over 50 draws), then per depth bin
(distance to the nearest observed pixel) n, mean |e|, mean calibrated half-width q*s, coverage, and q90(|e|/s)/q. A ratio of 1
means the calibrated scale keeps pace with the error at that depth; above 1 the interval is too narrow there.
usage: coverage_mechanism.py   (writes runs/ev3/mechanism.json)
"""
import json, os, sys
import numpy as np
from evirest.evaluation.metrics import load_dump
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json

ROOT = "/root/sate"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from raw_gbm import prep, calibrate  # noqa: E402
from conformal_detail import DBINS  # noqa: E402
TESTS = ("test_primary", "test_stress", "test_block2d", "test_stripes_w64")
HEADS = ("feat", "feat_tta", "evid", "feat_rm", "evid_rm")


def main():
    c = prep(load_dump(f"{ROOT}/runs/ev3/dump_cal_primary.npz"))
    jc = load_dump(f"{ROOT}/runs/ev3_joint/dump_cal_primary.npz")
    out = {}
    for tag in TESTS:
        t = prep(load_dump(f"{ROOT}/runs/ev3/dump_{tag}.npz"))
        dist = np.rint(np.expm1(t["log_dist"])).astype(np.int64)
        res = {}
        qs = calibrate(c, t, list(HEADS), "cluster")["heads"]
        for h in HEADS:
            q, s = qs[h]["q"]["mean"], t[f"s_{h}"].astype(np.float64)
            rows = []
            for lo, hi, lab in DBINS:
                m = (dist >= lo) & (dist <= hi)
                if m.sum() < 1000:
                    continue
                e, si = t["err"][m], s[m]
                rows.append(dict(depth=lab, n=int(m.sum()), mean_err=float(e.mean()), mean_halfwidth=float(q * si.mean()),
                                 cov=float((e <= q * si).mean()), q90_ratio=float(np.quantile(e / si, 0.9) / q)))
            res[h] = dict(q=q, bins=rows)
        jp = f"{ROOT}/runs/ev3_joint/dump_{tag}.npz"
        if os.path.exists(jp):
            J = prep(load_dump(jp))
            assert np.array_equal(J["chip"], t["chip"]) and np.array_equal(J["r"], t["r"])
            Jc = prep(dict(jc))
            q = calibrate(Jc, J, ["joint"], "cluster")["heads"]["joint"]["q"]["mean"]
            s = J["s_joint"].astype(np.float64)
            rows = []
            for lo, hi, lab in DBINS:
                m = (dist >= lo) & (dist <= hi)
                if m.sum() < 1000:
                    continue
                e, si = J["err"][m], s[m]
                rows.append(dict(depth=lab, n=int(m.sum()), mean_err=float(e.mean()), mean_halfwidth=float(q * si.mean()),
                                 cov=float((e <= q * si).mean()), q90_ratio=float(np.quantile(e / si, 0.9) / q)))
            res["joint"] = dict(q=q, bins=rows)
        out[tag] = res
        print(tag, {h: [round(b["q90_ratio"], 2) for b in v["bins"]] for h, v in res.items()}, flush=True)
    json.dump(out, open(f"{ROOT}/runs/ev3/mechanism.json", "w"), indent=1)


if __name__ == "__main__":
    main()
