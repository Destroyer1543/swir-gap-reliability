"""Interpretation of the cross-satellite check (review R1 iv): how well does genuinely *observed* Aqua b6 agree with
Terra b6 (same window, same 8-day period) on working-detector pixels? This is the noise floor of Terra as a reference
for Aqua. Compared with the reconstruction-vs-Terra error on dead-detector pixels (dump *_aquadead) of the same chips.
usage: modis_crosscheck.py RUN SPLIT"""
import sys, json, os
import numpy as np
import pandas as pd
from evirest.evaluation.metrics import load_dump
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

run, split = sys.argv[1], sys.argv[2]
RAW = "/root/sate/data/raw_modis"
AUX = "/root/sate/data/raw_modis_aux"
d = load_dump(f"/root/sate/runs/{run}/dump_{split}_aquadead.npz")
ch = d["_chips"]
rows = []
for ci, f in enumerate(ch.file.values):
    z = np.load(os.path.join(RAW, f))
    A, T = z["aqua"].astype(np.float64) * 1e-4, z["terra"].astype(np.float64) * 1e-4
    sl = (slice(64, 192), slice(64, 192))
    ok = z["valid_aqua"][sl] & z["valid_terra"][sl]
    work = ok & ~z["aqua_b6_fill"][sl]
    dead = ok & z["aqua_b6_fill"][sl]
    if work.sum() < 50 or dead.sum() < 50:
        continue
    a6, t6, a7, t7 = A[5][sl], T[5][sl], A[6][sl], T[6][sl]
    m = d["chip"] == ci
    qc = {}
    fa = os.path.join(AUX, f)
    if os.path.exists(fa):  # band-6 detector quality: 0 ideal, 7 noisy detector (8 = dead, the fill)
        q6 = (np.load(fa)["aqua_qc_500m"].astype(np.int64)[sl] >> 22) & 0xF
        for code, nm in ((0, "ideal"), (7, "noisy")):
            w = work & (q6 == code)
            qc[f"obs_vs_terra_b6_{nm}"] = np.abs(a6 - t6)[w].mean() if w.sum() >= 50 else np.nan
            qc[f"share_working_{nm}"] = w.sum() / max(work.sum(), 1)
    rows.append(dict(chip=ci, group=ch.group_id.values[ci], **qc, obs_vs_terra_b6=np.abs(a6 - t6)[work].mean(),
                     obs_vs_terra_b7_all=np.abs(a7 - t7)[ok].mean(),
                     obs_vs_terra_b6_bias=(a6 - t6)[work].mean(),
                     recon_vs_terra_b6_dead=np.abs(d["xhat"][m] - d["x"][m]).mean() if m.any() else np.nan,
                     recon_bias_dead=(d["xhat"][m] - d["x"][m]).mean() if m.any() else np.nan))
R = pd.DataFrame(rows).dropna(subset=["obs_vs_terra_b6", "recon_vs_terra_b6_dead"])
G = R.groupby("group").mean(numeric_only=True)
out = {k: float(G[k].mean()) for k in ("obs_vs_terra_b6", "obs_vs_terra_b7_all", "obs_vs_terra_b6_bias", "recon_vs_terra_b6_dead", "recon_bias_dead")}
for k in ("obs_vs_terra_b6_ideal", "obs_vs_terra_b6_noisy", "share_working_ideal", "share_working_noisy"):
    if k in G:
        out[k] = float(G[k].mean())
out["ratio_recon_to_obs_floor"] = out["recon_vs_terra_b6_dead"] / out["obs_vs_terra_b6"]
out["spearman_chip_floor_vs_recon"] = float(R[["obs_vs_terra_b6", "recon_vs_terra_b6_dead"]].corr("spearman").iloc[0, 1])
out["n_chips"], out["n_groups"] = int(len(R)), int(len(G))
print(json.dumps(out, indent=1))
json.dump(out, open(f"/root/sate/runs/{run}/crosscheck_{split}.json", "w"), indent=1)
