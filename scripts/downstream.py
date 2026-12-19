"""Downstream area-summary study (plan Sec. 9.3).

Regions = central 128x128 scoring region of each (chip, rep) (2.56 km squares; geometry fixed
before inference, independent of errors). For NDMI_B8A (B11 entries) and NBR_B8A (B12 entries):
  reference (intact product), complete-case (observed only), all reconstructions, selective
  (observed + accepted reconstructions; acceptance threshold on each score fixed on CAL to keep
  80% of hidden entries). Reports region-mean bias, exceedance-fraction bias, and region-level
  conformal intervals (one region per group).
"""
import argparse, json, os
import numpy as np
import pandas as pd

from evirest.evaluation.metrics import load_dump, conformal_q, nd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEN_MIN = 0.05
THRESH = [-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]


def region_table(d, score_keys, accept_thr, thr_idx):
    """One row per (chip, rep, index) with reference/complete-case/recon/selective means."""
    key = d["chip"].astype(np.int64) * 16 + d["rep"]
    summ_key = d["summ_chip"].astype(np.int64) * 16 + d["summ_rep"]
    rows = []
    den_ref = d["nir"] + d["x"]
    den_hat = d["nir"] + d["xhat"]
    with np.errstate(divide="ignore", invalid="ignore"):
        g_ref, g_hat = nd(d["nir"], d["x"]), nd(d["nir"], d["xhat"])
    elig = den_ref >= DEN_MIN
    abst = elig & (den_hat < DEN_MIN)
    use = elig & ~abst
    df = pd.DataFrame(dict(key=key, band=d["band"], use=use, g_hat=np.where(use, g_hat, 0.0),
                           g_ref=np.where(elig, g_ref, 0.0), elig=elig,
                           ex_hat=(g_hat > THRESH[thr_idx]) & use, ex_ref=(g_ref > THRESH[thr_idx]) & elig))
    for sk in score_keys:
        df[f"acc_{sk}"] = use & (d[sk] <= accept_thr[sk])
        df[f"gacc_{sk}"] = np.where(df[f"acc_{sk}"], df.g_hat, 0.0)
        df[f"exacc_{sk}"] = df[f"acc_{sk}"] & df.ex_hat
    agg = {c: "sum" for c in df.columns if c not in ("key", "band")}
    G = df.groupby(["key", "band"]).agg(agg).reset_index()
    S = pd.DataFrame({k[5:]: d[k] for k in d if k.startswith("summ_") and d[k].ndim == 1})
    S["key"] = summ_key
    C = {k: d[f"summ_{k}"] for k in ("C_obs_g1", "C_obs_g2", "C_all_g1", "C_all_g2")}
    S = S.reset_index().rename(columns={"index": "srow"})
    out = []
    for band, g in ((0, "g1"), (1, "g2")):
        Gb = G[G.band == band].set_index("key")
        Sb = S.set_index("key")
        j = Sb.join(Gb, how="inner")
        n_obs, s_obs = j[f"n_obs_{g}"], j[f"S_obs_{g}"]
        c_obs = C[f"C_obs_{g}"][j.srow.values, thr_idx]
        r = pd.DataFrame(dict(key=j.index, index=g, chip=j.chip.values,
                              n_elig=j[f"n_elig_{g}"], n_obs=n_obs, n_hid=j.elig, n_use=j.use,
                              ref=j[f"S_all_{g}"] / j[f"n_elig_{g}"],
                              cc=s_obs / n_obs.replace(0, np.nan),
                              rec=(s_obs + j.g_hat) / (n_obs + j.use),
                              ex_ref=C[f"C_all_{g}"][j.srow.values, thr_idx] / j[f"n_elig_{g}"],
                              ex_cc=c_obs / n_obs.replace(0, np.nan),
                              ex_rec=(c_obs + j.ex_hat) / (n_obs + j.use)))
        for sk in score_keys:
            na = j[f"acc_{sk}"]
            r[f"sel_{sk}"] = (s_obs + j[f"gacc_{sk}"]) / (n_obs + na)
            r[f"exsel_{sk}"] = (c_obs + j[f"exacc_{sk}"]) / (n_obs + na)
            r[f"accfrac_{sk}"] = na / j.use.replace(0, np.nan)
        out.append(r)
    R = pd.concat(out, ignore_index=True)
    R = R[R.n_hid > 0]
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--scores", default="feat,evid")
    ap.add_argument("--retain", type=float, default=0.8)
    ap.add_argument("--thr_idx", type=int, default=3, help="index into THRESH (default 0.1)")
    a = ap.parse_args()
    rdir = os.path.join(ROOT, "runs", a.run)
    d = load_dump(os.path.join(rdir, f"dump_{a.test}.npz"))
    c = load_dump(os.path.join(rdir, f"dump_{a.cal}.npz"))
    sks = [f"s_{s}" for s in a.scores.split(",")]
    # acceptance thresholds on index-sensitivity-scaled scores fixed on CAL
    acc_thr = {}
    for sk in sks:
        sc = 2 * np.abs(c["nir"]) / np.maximum(c["nir"] + c["xhat"], DEN_MIN) ** 2 * c[sk]
        acc_thr[sk] = float(np.quantile(sc, a.retain))
        for dd in (d, c):
            dd[sk + "_g"] = 2 * np.abs(dd["nir"]) / np.maximum(dd["nir"] + dd["xhat"], DEN_MIN) ** 2 * dd[sk]
    sks_g = [s + "_g" for s in sks]
    acc_thr = {s + "_g": v for s, v in acc_thr.items()}
    R = region_table(d, sks_g, acc_thr, a.thr_idx)
    chips = d["_chips"]
    R["group"] = chips.group_id.values[R.chip.values]
    res = {}
    for g in ("g1", "g2"):
        Rg = R[R["index"] == g]
        row = dict(n_regions=len(Rg), n_groups=Rg.group.nunique())
        for k in ["cc", "rec"] + [f"sel_{s}" for s in sks_g]:
            b = (Rg[k] - Rg.ref)
            gb = b.groupby(Rg.group).mean()  # group-level averaging
            row[f"{k}_bias"] = float(gb.mean())
            row[f"{k}_mabs"] = float(b.abs().groupby(Rg.group).mean().mean())
        for k in ["ex_cc", "ex_rec"] + [f"exsel_{s}" for s in sks_g]:
            b = (Rg[k] - Rg.ex_ref)
            row[f"{k}_bias"] = float(b.groupby(Rg.group).mean().mean())
            row[f"{k}_mabs"] = float(b.abs().groupby(Rg.group).mean().mean())
        for s in sks_g:
            row[f"accfrac_{s}"] = float(Rg[f"accfrac_{s}"].mean())
        res[g] = row
    json.dump(res, open(os.path.join(rdir, f"downstream_{a.test}.json"), "w"), indent=1)
    for g, row in res.items():
        print(f"== {g} (thr {THRESH[a.thr_idx]}) regions {row['n_regions']} groups {row['n_groups']}")
        for k, v in row.items():
            if k.startswith("n_"):
                continue
            print(f"  {k:28s} {v:+.5f}")


if __name__ == "__main__":
    main()
