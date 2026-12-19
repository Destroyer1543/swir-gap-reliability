"""Joint mean-variance comparator vs the evidence-based pipeline on identical hidden entries (RESEARCH.md §1.4i).

Loads runs/ev3_joint/dump_<tag>.npz (joint model: its own predictions and sigma) and runs/ev3/dump_<tag>.npz (plong_s0 +
heads), asserts identical entries, and reports: point MAE; ABSOLUTE MAE@80 and AURC_0.5 of the retained reconstructions
(each score ranks its own predictor's errors), with a paired group bootstrap of the differences; pixel-90 coverage and
interval score under the same group-unit calibration (raw_gbm.calibrate: one entry per group, 50 draws) and under the
cluster-unit reference calibration (cluster-equal coverage).
usage: joint_compare.py CAL_TAG TEST_TAG [TEST_TAG ...]   (writes runs/ev3_joint/jointcmp_<test>.json)
"""
import json, os, sys
import numpy as np
from evirest.evaluation.metrics import load_dump, binned_presort, binned_curve, aurc, RET
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json

ROOT = "/root/sate"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from raw_gbm import calibrate, prep  # noqa: E402  (same calibration sampler and coverage estimands)
I80 = int(np.argmin(np.abs(RET - 0.8)))
KEYS = ("chip", "rep", "band", "r", "c")
EV_HEADS = ("evid_rm", "feat", "feat_tta")


def load_pair(tag):
    J = prep(load_dump(f"{ROOT}/runs/ev3_joint/dump_{tag}.npz"))
    E = prep(load_dump(f"{ROOT}/runs/ev3/dump_{tag}.npz"))
    for k in KEYS:
        assert np.array_equal(J[k], E[k]), f"{tag}: entries differ in {k}"
    assert np.allclose(J["x"], E["x"]), f"{tag}: reference values differ"
    return J, E


def main():
    cal, tests = sys.argv[1], sys.argv[2:]
    Jc, Ec = load_pair(cal)
    for tag in tests:
        J, E = load_pair(tag)
        ginv, G = E["group"], E["G"]
        pre = {"joint": binned_presort(J, J["s_joint"], ginv, G, {"err": J["err"]})}
        for h in EV_HEADS:
            pre[h] = binned_presort(E, E[f"s_{h}"], ginv, G, {"err": E["err"]})
        pre["oracle_joint"] = binned_presort(J, J["err"], ginv, G, {"err": J["err"]})
        pre["oracle_plong"] = binned_presort(E, E["err"], ginv, G, {"err": E["err"]})
        stat = lambda m, w: (binned_curve(pre[m], w, "err")[I80], aurc(binned_curve(pre[m], w, "err")))
        w0 = np.ones(G)
        point = {m: dict(mae80=float(stat(m, w0)[0]), aurc=float(stat(m, w0)[1])) for m in pre}
        band_mae = lambda d: float(np.mean([d["err"][d["band"] == b].mean() for b in (0, 1) if (d["band"] == b).any()]))
        rng = np.random.default_rng(11)
        diffs = {f"joint_minus_{h}": {"mae80": [], "aurc": []} for h in EV_HEADS}
        for _ in range(1000):
            w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
            sj = stat("joint", w)
            for h in EV_HEADS:
                sh = stat(h, w)
                diffs[f"joint_minus_{h}"]["mae80"].append(sj[0] - sh[0])
                diffs[f"joint_minus_{h}"]["aurc"].append(sj[1] - sh[1])
        ci = {k: {m: dict(est=float(point["joint"][m] - point[k.split("joint_minus_")[1]][m]),
                          lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5))) for m, v in dv.items()}
              for k, dv in diffs.items()}
        calj = calibrate(Jc, J, ["joint"], "group")
        cale = calibrate(Ec, E, list(EV_HEADS), "group")
        calj_c = calibrate(Jc, J, ["joint"], "cluster")  # reference analysis: cluster units, cluster-equal coverage
        cale_c = calibrate(Ec, E, list(EV_HEADS), "cluster")
        res = dict(test=tag, cal=cal, n_entries=int(len(J["x"])), n_groups=int(G),
                   point_mae=dict(joint=band_mae(J), plong_s0=band_mae(E)), selective=point, paired_differences=ci,
                   calibration=dict(joint=calj["heads"]["joint"], **cale["heads"]), n_cal_units=calj["n_cal_units"],
                   calibration_cluster=dict(joint=calj_c["heads"]["joint"], **cale_c["heads"]), n_cal_clusters=calj_c["n_cal_units"])
        fn = f"{ROOT}/runs/ev3_joint/jointcmp_{tag}.json"
        json.dump(res, open(fn, "w"), indent=1)
        print(tag, "point MAE joint/plong", round(1e3 * res["point_mae"]["joint"], 3), round(1e3 * res["point_mae"]["plong_s0"], 3),
              "MAE@80", {m: round(1e3 * v["mae80"], 3) for m, v in point.items()},
              "cov", {h: round(v["cov_ge"]["mean"], 3) for h, v in res["calibration"].items()}, flush=True)


if __name__ == "__main__":
    main()
