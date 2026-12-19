"""Joint comparator on any pair of runs and tags (RESEARCH.md §1.4j J1, J3, J7): the measurements of joint_compare.py with
the joint run, the evidence run and the calibration tags as arguments, and only the heads the evidence dump holds.
Group-unit and cluster-unit calibration; entries asserted identical; each score ranks its own predictor's errors.
usage: joint_compare2.py --joint ev3_joint --ev ev3 --cal cal_primary [--ev_cal cal_primary] [--label s] TEST [TEST ...]
       (writes runs/<joint>/jointcmp2_<test>_<cal>_vs_<ev>.json)
"""
import argparse, json, os, sys
import numpy as np
from evirest.evaluation.metrics import load_dump, binned_presort, binned_curve, aurc, RET
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json

ROOT = "/root/sate"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from raw_gbm import calibrate, prep  # noqa: E402
I80 = int(np.argmin(np.abs(RET - 0.8)))
KEYS = ("chip", "rep", "band", "r", "c")
WANT = ("evid_rm", "evid", "feat_rm", "feat", "feat_tta")


def pair(jrun, jtag, erun, etag):
    J = prep(load_dump(f"{ROOT}/runs/{jrun}/dump_{jtag}.npz"))
    E = prep(load_dump(f"{ROOT}/runs/{erun}/dump_{etag}.npz"))
    for k in KEYS:
        assert np.array_equal(J[k], E[k]), f"{jtag}: entries differ in {k}"
    assert np.allclose(J["x"], E["x"]), f"{jtag}: reference values differ"
    return J, E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", required=True)
    ap.add_argument("--ev", required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--ev_cal", default=None)
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("tests", nargs="+")
    a = ap.parse_args()
    Jc, Ec = pair(a.joint, a.cal, a.ev, a.ev_cal or a.cal)
    for tag in a.tests:
        J, E = pair(a.joint, tag, a.ev, tag)
        heads = [h for h in WANT if f"s_{h}" in E and f"s_{h}" in Ec]
        ginv, G = E["group"], E["G"]
        pre = {"joint": binned_presort(J, J["s_joint"], ginv, G, {"err": J["err"]})}
        for h in heads:
            pre[h] = binned_presort(E, E[f"s_{h}"], ginv, G, {"err": E["err"]})
        pre["oracle_joint"] = binned_presort(J, J["err"], ginv, G, {"err": J["err"]})
        pre["oracle_ev"] = binned_presort(E, E["err"], ginv, G, {"err": E["err"]})
        stat = lambda m, w: (binned_curve(pre[m], w, "err")[I80], aurc(binned_curve(pre[m], w, "err")))
        w0 = np.ones(G)
        point = {m: dict(mae80=float(stat(m, w0)[0]), aurc=float(stat(m, w0)[1])) for m in pre}
        band_mae = lambda d: float(np.mean([d["err"][d["band"] == b].mean() for b in (0, 1) if (d["band"] == b).any()]))
        rng = np.random.default_rng(11)
        diffs = {h: {"mae80": [], "aurc": []} for h in heads}
        for _ in range(a.nboot):
            w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
            sj = stat("joint", w)
            for h in heads:
                sh = stat(h, w)
                diffs[h]["mae80"].append(sj[0] - sh[0])
                diffs[h]["aurc"].append(sj[1] - sh[1])
        ci = {f"joint_minus_{h}": {m: dict(est=float(point["joint"][m] - point[h][m]), lo=float(np.percentile(v, 2.5)),
                                           hi=float(np.percentile(v, 97.5))) for m, v in dv.items()} for h, dv in diffs.items()}
        g, c = calibrate(Jc, J, ["joint"], "group"), calibrate(Jc, J, ["joint"], "cluster")
        ge, ce = calibrate(Ec, E, heads, "group"), calibrate(Ec, E, heads, "cluster")
        res = dict(test=tag, cal=a.cal, ev_cal=a.ev_cal or a.cal, joint_run=a.joint, ev_run=a.ev, n_entries=int(len(J["x"])), n_groups=int(G),
                   point_mae=dict(joint=band_mae(J), ev=band_mae(E)), selective=point, paired_differences=ci,
                   calibration=dict(joint=g["heads"]["joint"], **ge["heads"]),
                   calibration_cluster=dict(joint=c["heads"]["joint"], **ce["heads"]))
        fn = f"{ROOT}/runs/{a.joint}/jointcmp2_{tag}_{a.cal}_vs_{a.ev}.json"
        json.dump(res, open(fn, "w"), indent=1)
        print(tag, "point", round(1e3 * res["point_mae"]["joint"], 3), round(1e3 * res["point_mae"]["ev"], 3),
              "MAE@80", {m: round(1e3 * v["mae80"], 3) for m, v in point.items()},
              "cov ce", {h: round(v["cov_ce"]["mean"], 3) for h, v in res["calibration_cluster"].items()}, flush=True)


if __name__ == "__main__":
    main()
