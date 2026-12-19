"""MODIS inference with the split unit (whole MODIS tile, ~1100 km) as the resampling cluster instead of chip location.
Paired evid_rm vs comparators: relative AURC0.5 and MAE@80 improvement, group (location) vs tile bootstrap.
usage: modis_tileboot.py RUN TAG [--comp feat,geom,evid]"""
import argparse, json
import numpy as np
import pandas as pd
from evirest.evaluation.metrics import load_dump, RET, aurc, binned_presort, binned_curve, raw_scales, load_raw_spec, RAW_SRC
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

I80 = int(np.argmin(np.abs(RET - 0.8)))
ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("tag")
ap.add_argument("--comp", default="feat,geom,evid")
ap.add_argument("--nboot", type=int, default=2000)
ap.add_argument("--raw", action="store_true", help="add untrained scene-adaptive scores: local-PCA conditional variance "
                "(raw_var), local-neural disagreement (raw_dis), median error of the LOCAL SPECTRAL model on disjoint "
                "nearby audit spectra (raw_audit; not the re-mask audit), and, when the dump stores it, the raw "
                "re-mask audit error in 65-px windows (raw_rm)")
ap.add_argument("--raw_spec", default=None, help="tag of runs/RUN/raw_spec_<tag>.json: frozen raw-score specification "
                "(fit_raw_spec.py on dev), the same one used for calibration; required with --raw")
ap.add_argument("--raw_scores", default="raw_var,raw_dis,raw_rm,raw_audit,raw_fit", help="raw scores to add (those whose "
                "source fields the dump stores)")
a = ap.parse_args()
comp = a.comp.split(",")
d = load_dump(f"/root/sate/runs/{a.run}/dump_{a.tag}.npz")
d["err"] = np.abs(d["xhat"] - d["x"]).astype(np.float64)
if a.raw:  # higher raw evidence = less reliable; ties broken randomly in binned_presort
    if not a.raw_spec:
        raise SystemExit("--raw needs --raw_spec")
    spec = load_raw_spec(a.run, a.raw_spec)
    raws = [h for h in a.raw_scores.split(",") if all(k in d for k in RAW_SRC[h])]
    raw_counts = raw_scales(d, raws, spec)  # frozen spec: same untrained scores as used for calibration
    comp += raws
ch = d["_chips"]
loc = pd.factorize(ch.group_id)[0][d["chip"]]
tile = pd.factorize(ch.tile)[0][d["chip"]]
res = dict(run=a.run, tag=a.tag, raw_spec=a.raw_spec, raw_counts=raw_counts if a.raw else {}, n_locations=int(loc.max() + 1), n_tiles=int(tile.max() + 1))
for name, cl in (("location", loc), ("tile", tile)):
    ug, ginv = np.unique(cl, return_inverse=True)
    G = len(ug)
    pre = {n: binned_presort(d, d[f"s_{n}"], ginv, G, {"err": d["err"]}) for n in ["evid_rm"] + comp}

    def eff(w):
        cm = binned_curve(pre["evid_rm"], w, "err")
        o = {}
        for n in comp:
            cn = binned_curve(pre[n], w, "err")
            o[f"rel_aurc_{n}"] = (aurc(cn) - aurc(cm)) / aurc(cn)
            o[f"rel_mae80_{n}"] = (cn[I80] - cm[I80]) / cn[I80]
        return o
    est = eff(np.ones(G))
    rng = np.random.default_rng(21)
    boots = [eff(np.bincount(rng.integers(0, G, G), minlength=G).astype(float)) for _ in range(a.nboot)]
    res[name] = {k: dict(est=float(v), lo=float(np.percentile([b[k] for b in boots], 2.5)),
                         hi=float(np.percentile([b[k] for b in boots], 97.5))) for k, v in est.items()}
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: [round(100 * x, 2) for x in vv.values()] for kk, vv in v.items() if "feat" in kk})
                  for k, v in res.items()}))
json.dump(res, open(f"/root/sate/runs/{a.run}/tileboot_{a.tag}.json", "w"), indent=1)
