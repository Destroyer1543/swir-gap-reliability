"""Aggregate fixed-geometry sweep / shuffle / evidence-removal dumps of one evaluation run.

For each dump tag: point MAE (U-Net + baselines), per-head AURC0.5 and MAE@80 (equal-weight bands),
and block/pixel conformal coverage + width with the FROZEN primary calibrator (cal_primary).
usage: sweep_table.py --run ev_main --heads feat,evid,evid_rm --tags test_stripes_w1,... [--cal cal_primary]
"""
import argparse, json, os, glob
import numpy as np

from evirest.evaluation.metrics import load_dump, risk_curve, aurc, RET, calibrate_and_test
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def curve(d, err, s):
    return np.mean([risk_curve(err[d["band"] == b], s[d["band"] == b]) for b in (0, 1)], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--heads", default="feat,evid,evid_rm")
    ap.add_argument("--tags", default="", help="comma list; default = all dump_test_* except primary/stress")
    ap.add_argument("--cal", default="cal_primary")
    ap.add_argument("--out", default="sweep")
    a = ap.parse_args()
    rdir = os.path.join(ROOT, "runs", a.run)
    tags = a.tags.split(",") if a.tags else sorted(
        os.path.basename(p)[5:-4] for p in glob.glob(os.path.join(rdir, "dump_test_*.npz"))
        if not p.endswith(("test_primary.npz", "test_stress.npz")))
    heads = a.heads.split(",")
    cal = load_dump(os.path.join(rdir, f"dump_{a.cal}.npz"))
    cal["err"] = np.abs(cal["xhat"] - cal["x"])
    i80 = int(np.argmin(np.abs(RET - 0.8)))
    rows = []
    for t in tags:
        p = os.path.join(rdir, f"dump_{t}.npz")
        if not os.path.exists(p):
            continue
        d = load_dump(p)
        d["err"] = np.abs(d["xhat"] - d["x"])
        row = dict(tag=t, n=int(len(d["x"])), groups=int(len(np.unique(d["group"]))))
        for k in ["xhat", "local", "ridge", "lin", "harm"]:
            if k in d and len(d[k]) == len(d["x"]):
                row[f"mae_{k}"] = float(np.mean([np.abs(d[k] - d["x"])[d["band"] == b].mean() for b in (0, 1)]))
        row["aurc_oracle"] = aurc(curve(d, d["err"], d["err"]))
        for h in heads:
            if f"s_{h}" not in d:
                continue
            c = curve(d, d["err"], d[f"s_{h}"])
            row[f"aurc_{h}"], row[f"mae80_{h}"] = aurc(c), float(c[i80])
            cal["_s"], d["_s"] = cal[f"s_{h}"], d[f"s_{h}"]
            cr = calibrate_and_test(cal, d, "_s", test_units_per_group=10)
            row[f"blk90cov_{h}"], row[f"blk90w_{h}"] = cr["block_90"]["coverage"], cr["block_90"]["width_mean"]
            row[f"px90cov_{h}"], row[f"px90w_{h}"] = cr["pixel_90"]["coverage"], cr["pixel_90"]["width_mean"]
        rows.append(row)
        print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    json.dump(rows, open(os.path.join(rdir, f"{a.out}.json"), "w"), indent=1)
    # markdown
    cols = ["tag", "mae_xhat", "mae_local", "mae_lin"] + [f"mae80_{h}" for h in heads] + \
           [f"px90cov_{h}" for h in heads] + [f"px90w_{h}" for h in heads]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        md.append("| " + " | ".join(str(r.get(c, "")) if c == "tag" else
                                     (f"{r[c]:.5f}" if c in r else "") for c in cols) + " |")
    open(os.path.join(rdir, f"{a.out}.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
