"""Spatial-dependence sensitivity of the paired reliability comparison (main score vs comparators).

Resampling units: group (as in the reports), 2-degree macro-cell (the split construction unit), 10-degree block,
plus leave-one-continent-out (jackknife). Endpoints: AURC over retention 0.5-1 (preregistered primary) and
MAE@80 (secondary), both as relative improvement of the main score over the comparator. Also per-continent and
per-biome effects with within-stratum group bootstrap (heterogeneity; exploratory).

usage: spatial_boot.py RUN TEST_TAG [--main evid_rm] [--comp feat,feat_rm,evid,geom,const,raw_dis,raw_var,raw_rm] [--nboot 1000]
"""
import argparse, json
import numpy as np
import pandas as pd
from evirest.evaluation.metrics import load_dump, RET, aurc, binned_presort, binned_curve, raw_scales, load_raw_spec
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = "/root/sate"
I80 = int(np.argmin(np.abs(RET - 0.8)))


def curve(pre, w):
    if w.sum() <= 0:
        return None
    return binned_curve(pre, w, "err")


def effects(pre, main, comp, w):
    cm = curve(pre[main], w)
    if cm is None:
        return None
    out = {}
    for n in comp:
        cn = curve(pre[n], w)
        out[f"rel_aurc_{n}"] = (aurc(cn) - aurc(cm)) / aurc(cn)
        out[f"rel_mae80_{n}"] = (cn[I80] - cm[I80]) / cn[I80]
    return out


def ci(rows, est):
    return {k: dict(est=float(est[k]), lo=float(np.percentile([r[k] for r in rows], 2.5)),
                    hi=float(np.percentile([r[k] for r in rows], 97.5)),
                    p_le0=float(np.mean([r[k] <= 0 for r in rows])),
                    se=float(np.std([r[k] for r in rows], ddof=1))) for k in est}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("test")
    ap.add_argument("--main", default="evid_rm")
    ap.add_argument("--comp", default="feat,feat_rm,evid,geom,const")
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--nboot_strata", type=int, default=400)
    ap.add_argument("--raw_spec", default=None, help="tag of runs/RUN/raw_spec_<tag>.json: frozen raw-score specification "
                    "(fit_raw_spec.py on dev), the same one used for calibration")
    a = ap.parse_args()
    comp = a.comp.split(",")
    d = load_dump(f"{ROOT}/runs/{a.run}/dump_{a.test}.npz")
    d["err"] = np.abs(d["xhat"] - d["x"]).astype(np.float64)
    raws = [n for n in comp if n.startswith("raw_")]
    if raws and not a.raw_spec:
        raise SystemExit("raw_* comparators need --raw_spec")
    raw_counts = raw_scales(d, raws, load_raw_spec(a.run, a.raw_spec)) if raws else {}  # untrained scores: s_raw_*
    gids = np.asarray(d["_groups"])
    G = len(gids)
    ginv = d["group"]
    meta = pd.read_csv(f"{ROOT}/data/manifest/groups.csv").set_index("group_id")
    meta = meta.join(pd.read_csv(f"{ROOT}/data/manifest/group_biome.csv").set_index("group_id")).loc[gids]
    meta["blk10"] = (np.floor(meta.lon / 10).astype(int).astype(str) + "_" + np.floor(meta.lat / 10).astype(int).astype(str))
    pre = {n: binned_presort(d, d[f"s_{n}"], ginv, G, {"err": d["err"]}) for n in [a.main] + comp}
    est = effects(pre, a.main, comp, np.ones(G))
    res = dict(meta=dict(run=a.run, test=a.test, main=a.main, n_groups=G, nboot=a.nboot, raw_spec=a.raw_spec,
                         raw_counts=raw_counts),
               point=est, schemes={})
    for scheme, col in (("group", None), ("macro2deg", "macro"), ("block10deg", "blk10")):
        lab = np.arange(G) if col is None else pd.factorize(meta[col].values)[0]
        K = lab.max() + 1
        rng = np.random.default_rng(11)
        rows = []
        for _ in range(a.nboot):
            cnt = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
            rows.append(effects(pre, a.main, comp, cnt[lab]))
        res["schemes"][scheme] = dict(n_clusters=int(K), **ci(rows, est))
        print(scheme, K, {k: (round(100 * v["est"], 2), round(100 * v["lo"], 2), round(100 * v["hi"], 2))
                          for k, v in res["schemes"][scheme].items() if isinstance(v, dict) and ("feat" in k)}, flush=True)
    # leave-one-continent-out
    loo = {}
    for cont in sorted(meta.CONTINENT.unique()):
        w = (meta.CONTINENT.values != cont).astype(float)
        if w.sum() == 0:  # single-continent split (S. America): nothing left
            continue
        loo[cont] = dict(n_groups_left_out=int((w == 0).sum()), **{k: float(v) for k, v in effects(pre, a.main, comp, w).items()})
    res["leave_one_continent_out"] = loo
    # heterogeneity: per continent / per biome effect with within-stratum group bootstrap
    het = {}
    for col in ("CONTINENT", "biome"):
        het[col] = {}
        for val, idx in meta.reset_index().groupby(col).indices.items():
            if len(idx) < 8:
                continue
            keep = np.zeros(G, bool)
            keep[idx] = True
            sub = pre  # binned: zero weight outside the stratum
            w0 = keep.astype(float)
            e0 = effects(sub, a.main, comp, w0)
            rng = np.random.default_rng(12)
            rows = []
            for _ in range(a.nboot_strata):
                w = np.zeros(G)
                np.add.at(w, idx[rng.integers(0, len(idx), len(idx))], 1.0)
                rows.append(effects(sub, a.main, comp, w))
            het[col][val] = dict(n_groups=int(len(idx)), **ci(rows, e0))
            print(col, val, len(idx), round(100 * e0["rel_mae80_feat"], 2), round(100 * e0["rel_aurc_feat"], 2), flush=True)
    res["heterogeneity"] = het
    fn = f"{ROOT}/runs/{a.run}/spatialboot_{a.test}_{a.main}.json"
    json.dump(res, open(fn, "w"), indent=1)
    print("wrote", fn)


if __name__ == "__main__":
    main()
