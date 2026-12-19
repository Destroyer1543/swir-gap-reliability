"""Index-error eligibility: reference-conditioned (analysis default; requires the hidden reference, not deployable)
vs prediction-only (deployable: uses the reconstruction and observed NIR only). Reports how often the two rules
disagree and the index selective-risk comparison under the prediction-only rule (reference index clipped to
[-1, 1] where the reference denominator is tiny).
usage: index_elig.py RUN TEST_TAG [--heads feat,evid_rm]"""
import argparse, json
import numpy as np
from evirest.evaluation.metrics import load_dump, nd, RET, aurc
from analyze import DEN_MIN, index_scale, per_band_curve
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("test")
ap.add_argument("--heads", default="feat,feat_rm,evid,evid_rm")
a = ap.parse_args()
d = load_dump(f"/root/sate/runs/{a.run}/dump_{a.test}.npz")
den_ref, den_hat = d["nir"] + d["x"], d["nir"] + d["xhat"]
e_ref, e_hat = den_ref >= DEN_MIN, den_hat >= DEN_MIN
with np.errstate(divide="ignore", invalid="ignore"):
    g_ref = np.clip(nd(d["nir"], d["x"]), -1, 1)
    g_hat = nd(d["nir"], d["xhat"])
out = dict(n=int(len(d["x"])), frac_ref_elig=float(e_ref.mean()), frac_pred_elig=float(e_hat.mean()),
           frac_both=float((e_ref & e_hat).mean()), frac_pred_not_ref=float((e_hat & ~e_ref).mean()),
           frac_ref_not_pred=float((e_ref & ~e_hat).mean()), rules={})
i80 = int(np.argmin(np.abs(RET - 0.8)))
for rule, m in (("reference_conditioned", e_ref & e_hat), ("prediction_only", e_hat)):
    gerr = np.where(m, np.abs(g_hat - g_ref), np.nan)
    res = {}
    for h in a.heads.split(","):
        s = np.nan_to_num(index_scale(d, d[f"s_{h}"]), nan=0.0)
        c = per_band_curve(d, gerr, s)
        res[h] = dict(aurc_index=aurc(c), gmae80=float(c[i80]), gmae100=float(c[-1]))
    out["rules"][rule] = res
print(json.dumps(out, indent=1))
json.dump(out, open(f"/root/sate/runs/{a.run}/indexelig_{a.test}.json", "w"), indent=1)
