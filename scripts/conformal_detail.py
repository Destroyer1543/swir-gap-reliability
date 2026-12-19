"""Conformal coverage in detail: estimands, conditional coverage, per-group coverage distribution, draw-to-draw
distribution of the deployed calibrator, and a matched-coverage width diagnostic.

Estimands (pixel and 16x16-block units; one calibration unit per calibration group):
  ge     expected coverage of a test unit drawn like a calibration unit (group uniformly, then a unit within the
         group): group-equal mean of within-group coverage. The split-conformal guarantee concerns this quantity,
         in expectation over calibration draws, when calibration and test groups are exchangeable.
  entry  pooled over all hidden test entries (every missing pixel-band weighted equally). No guarantee.
Width and interval score are reported under both weightings. Test-side values are exact expectations over all
test entries / blocks (no test-unit sampling); draws vary only the calibration units, so their spread is the
realized-coverage variability of one deployed calibrator.
Matched coverage: per head, the multiplier giving exactly 90% empirical test coverage (oracle, diagnostic only).

Calibration-unit sensitivity (--cal_unit cluster): one calibration unit per spatial cluster (S2 2-degree macro-cell,
the split-construction unit; MODIS whole tile), drawn hierarchically (cluster -> group -> unit). The matching
test estimand 'ce' is the cluster-equal mean of group-equal coverage. --cal_boot additionally resamples the
calibration clusters (or groups) with replacement in every draw, so the draw spread includes variation from
drawing different calibration geographies; without it the draws are CONDITIONAL on the fixed calibration set.

usage: conformal_detail.py RUN CAL_TAG TEST_TAG [--heads a,b] [--draws 50] [--alpha 0.1] [--abstain]
"""
import argparse, json, os
import numpy as np
import pandas as pd
from evirest.evaluation.metrics import (load_dump, conformal_q, support_mask, subset, spatial_clusters, raw_scales, RAW_SRC,
                                        load_raw_spec)
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = "/root/sate"
MAN = os.path.join(ROOT, "data", "manifest")
KEYS = ("chip", "rep", "band", "r", "c", "x", "xhat", "scl", "family", "width", "log_dist", "fail")
FAM = ["isolated", "stripes", "bursts", "block2d", "wholeband", "slc", "pseudo"]
SCL = {4: "vegetation", 5: "bare/not vegetated", 6: "water"}
WBINS = [(-99, 0, "n/a"), (1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 8, "5-8"), (9, 16, "9-16"),
         (17, 32, "17-32"), (33, 999, "33-64")]
DBINS = [(1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 8, "5-8"), (9, 16, "9-16"), (17, 32, "17-32"),
         (33, 10 ** 6, ">32")]


def load(run, tag, heads, abstain, spec=None):
    d = load_dump(f"{ROOT}/runs/{run}/dump_{tag}.npz")
    raw_keys = {k for h in heads for k in RAW_SRC.get(h, ())}
    d = {k: v for k, v in d.items() if k in KEYS or k in ("group", "_chips", "_groups") or k in [f"s_{h}" for h in heads]
         or k in raw_keys}
    if abstain:
        d = subset(d, support_mask(d))
    if len(d["x"]) == 0:  # empty supported population: no interval summary is produced
        raise SystemExit(f"{tag}: no supported entries; nothing to calibrate or evaluate")
    if any(h.startswith("raw_") for h in heads) and spec is None:
        raise SystemExit("untrained raw_* scores need --raw_spec (frozen specification fitted on an independent split)")
    d["raw_counts"] = raw_scales(d, heads, spec) if spec is not None else {}
    d["err"] = np.abs(d["xhat"] - d["x"]).astype(np.float64)
    G = int(d["group"].max()) + 1
    d["G"] = G
    d["gcount"] = np.bincount(d["group"], minlength=G)
    d["clab"], d["cname"] = spatial_clusters(d)
    # 16x16 block units (both bands), sampler: chip-rep uniformly within group, then block uniformly
    assert d["rep"].max() < 16, "chip-replicate code chip*16+rep needs < 16 replicates"
    cr = d["chip"].astype(np.int64) * 16 + d["rep"]
    bk = cr * 64 + (d["r"].astype(np.int64) // 16) * 8 + d["c"] // 16
    d["bcode"], buniq = pd.factorize(bk)
    bcr = buniq // 64
    bgroup = np.zeros(len(buniq), np.int64)
    bgroup[d["bcode"]] = d["group"]
    crc, _ = pd.factorize(bcr)
    ncr_g = pd.Series(crc).groupby(bgroup).nunique().reindex(range(G), fill_value=0).values
    nb_cr = np.bincount(crc)
    d["bgroup"], d["bcr"] = bgroup, crc
    d["bw"] = 1.0 / (ncr_g[bgroup] * nb_cr[crc])  # sampler probability of each block within its group
    d["border"] = np.argsort(d["bcode"], kind="stable")
    d["bstart"] = np.r_[0, np.cumsum(np.bincount(d["bcode"]))[:-1]]
    return d


def block_max(d, s):
    ratio = (d["err"] / s)[d["border"]]
    return np.maximum.reduceat(ratio, d["bstart"])


def strata(d, run_groups):
    """Entry-level stratum codes: name -> (codes, labels)."""
    gid = d["_chips"].group_id.values[d["chip"]]
    out = {"band": (d["band"].astype(int), ["B11", "B12"])}
    if run_groups is not None:
        for col in ("biome", "CONTINENT"):
            if col in run_groups:
                lab = run_groups[col].reindex(gid).fillna("n/a").values
                codes, uniq = pd.factorize(lab)
                out[col.lower()] = (codes, list(uniq))
    sc = np.array([SCL.get(int(v), "other") for v in range(256)])[d["scl"]]
    codes, uniq = pd.factorize(sc)
    out["surface"] = (codes, list(uniq))
    w = d["width"].astype(int)
    out["gap_width_px"] = (np.select([(w >= a) & (w <= b) for a, b, _ in WBINS], range(len(WBINS)), -1),
                           [l for *_, l in WBINS])
    dist = np.rint(np.expm1(d["log_dist"])).astype(np.int64)
    out["dist_to_observed_px"] = (np.select([(dist >= a) & (dist <= b) for a, b, _ in DBINS], range(len(DBINS)), -1),
                                  [l for *_, l in DBINS])
    out["family"] = (d["family"].astype(int), FAM)
    return out


def ge_mean(v, g, G, gcount):
    s = np.bincount(g, weights=v, minlength=G)
    ok = gcount > 0
    return float(np.mean(s[ok] / gcount[ok]))


def pixel_metrics(t, s, q, alpha):
    cov = t["err"] <= q * s
    w = 2 * q * s
    isc = w + (2 / alpha) * np.maximum(t["err"] - q * s, 0)
    G, g, gc = t["G"], t["group"], t["gcount"]
    pg = np.bincount(g, weights=cov, minlength=G)[gc > 0] / gc[gc > 0]
    cl = t["clab"][gc > 0]
    cov_ce = float(np.mean(np.bincount(cl, weights=pg)[np.bincount(cl) > 0] / np.bincount(cl)[np.bincount(cl) > 0]))
    res = dict(cov_ge=float(pg.mean()), cov_ce=cov_ce, cov_entry=float(cov.mean()),
               width_ge=ge_mean(w, g, G, gc), width_entry=float(w.mean()),
               is_ge=ge_mean(isc, g, G, gc), is_entry=float(isc.mean()))
    for b, nm in ((0, "B11"), (1, "B12")):
        m = t["band"] == b
        gcb = np.bincount(g[m], minlength=G)
        res[f"cov_ge_{nm}"] = ge_mean(cov[m].astype(float), g[m], G, gcb)
        res[f"width_entry_{nm}"] = float(w[m].mean())
    res["grp_p05"], res["grp_p10"], res["grp_p25"], res["grp_p50"] = np.percentile(pg, [5, 10, 25, 50]).tolist()
    res["grp_lt80"], res["grp_lt70"] = float(np.mean(pg < 0.8)), float(np.mean(pg < 0.7))
    return res, cov


def strat_cov(t, cov, codes, K):
    G, g = t["G"], t["group"]
    ok = codes >= 0
    ent = np.bincount(codes[ok], weights=cov[ok], minlength=K)
    n = np.bincount(codes[ok], minlength=K)
    key = g[ok] * K + codes[ok]
    gs = np.bincount(key, weights=cov[ok], minlength=G * K).reshape(G, K)
    gn = np.bincount(key, minlength=G * K).reshape(G, K)
    with np.errstate(invalid="ignore", divide="ignore"):
        ge = np.nanmean(np.where(gn > 0, gs / np.maximum(gn, 1), np.nan), 0)
    return ent / np.maximum(n, 1), ge, n, (gn > 0).sum(0)


def matched(t, s, alpha):
    """Oracle multipliers giving exactly 1-alpha entry-pooled and group-equal test coverage."""
    ratio = t["err"] / s
    out = {}
    q_e = float(np.quantile(ratio, 1 - alpha))
    G, g, gc = t["G"], t["group"], t["gcount"]
    lo, hi = 0.0, float(ratio.max())  # guaranteed bracket: every group fully covered at the maximum ratio
    for _ in range(80):
        mid = (lo + hi) / 2
        c = np.bincount(g, weights=ratio <= mid, minlength=G)[gc > 0] / gc[gc > 0]
        lo, hi = (mid, hi) if c.mean() < 1 - alpha else (lo, mid)
    q_g = hi
    for nm, q in (("entry", q_e), ("ge", q_g)):
        w = 2 * q * s
        isc = w + (2 / alpha) * np.maximum(t["err"] - q * s, 0)
        out[nm] = dict(q=q, width_entry=float(w.mean()), width_ge=ge_mean(w, g, G, gc), is_entry=float(isc.mean()),
                       is_ge=ge_mean(isc, g, G, gc))
    return out


def summarize(vals):
    a = np.array(vals, float)
    return dict(mean=float(a.mean()), sd=float(a.std()), p05=float(np.percentile(a, 5)),
                p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("cal")
    ap.add_argument("test")
    ap.add_argument("--heads", default="const,geom,feat,feat_rm,evid,evid_rm")
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--abstain", action="store_true")
    ap.add_argument("--groups", default="s2", help="s2 | none: attach biome/continent strata")
    ap.add_argument("--cal_unit", default="group", help="group | cluster (one calibration unit per spatial cluster)")
    ap.add_argument("--cal_boot", action="store_true", help="resample calibration clusters/groups in every draw")
    ap.add_argument("--raw_spec", default=None, help="tag of runs/RUN/raw_spec_<tag>.json (fit_raw_spec.py on dev): frozen "
                    "floors / fill values / fitted mapping for raw_* scores, used unchanged on cal and test")
    a = ap.parse_args()
    heads = a.heads.split(",")
    spec = load_raw_spec(a.run, a.raw_spec) if a.raw_spec else None
    c = load(a.run, a.cal, heads, a.abstain, spec)
    t = load(a.run, a.test, heads, a.abstain, spec)
    rg = None
    if a.groups == "s2":
        rg = pd.read_csv(f"{MAN}/groups.csv").set_index("group_id")
        rg = rg.join(pd.read_csv(f"{MAN}/group_biome.csv").set_index("group_id"))
    st = strata(t, rg)
    # calibration samplers (vectorized): pixel = uniform entry per group; block = chip-rep then block
    corder = np.argsort(c["group"], kind="stable")
    cstart = np.r_[0, np.cumsum(c["gcount"])[:-1]]
    cg = np.where(c["gcount"] > 0)[0]
    groups_of = pd.Series(cg).groupby(c["clab"][cg]).apply(np.array)  # cluster -> its calibration groups
    units = cg if a.cal_unit == "group" else np.asarray(groups_of.index)

    def draw_groups(rng):
        """Calibration group of each calibration unit for one draw."""
        u = units[rng.integers(0, len(units), len(units))] if a.cal_boot else units
        if a.cal_unit == "group":
            return u
        return np.array([groups_of[k][rng.integers(len(groups_of[k]))] for k in u])
    border = np.lexsort((np.arange(len(c["bgroup"])), c["bcr"], c["bgroup"]))
    bg, bcr = c["bgroup"][border], c["bcr"][border]
    crs_by_g = pd.Series(bcr).groupby(bg).unique()
    blocks_by_cr = pd.Series(border).groupby(bcr).apply(np.array)
    out = {}
    for h in heads:
        sc, stt = c[f"s_{h}"].astype(np.float64), t[f"s_{h}"].astype(np.float64)
        cratio = c["err"] / sc
        cbmax, tbmax = block_max(c, sc), block_max(t, stt)
        draws = {k: [] for k in ("q_px", "q_blk", "cov_blk_ge")}
        sacc = {k: [] for k in st}
        for r in range(a.draws):
            rng = np.random.default_rng(1000 + r)
            gsel = draw_groups(rng)
            pick = corder[cstart[gsel] + (rng.random(len(gsel)) * c["gcount"][gsel]).astype(int)]
            q_px = conformal_q(cratio[pick], a.alpha)
            bpick = []
            for gi in gsel:
                crs = crs_by_g[gi]
                bl = blocks_by_cr[crs[rng.integers(len(crs))]]
                bpick.append(bl[rng.integers(len(bl))])
            q_blk = conformal_q(cbmax[np.array(bpick)], a.alpha)
            pm, cov = pixel_metrics(t, stt, q_px, a.alpha)
            for k, v in pm.items():
                draws.setdefault(k, []).append(v)
            draws["q_px"].append(q_px)
            draws["q_blk"].append(q_blk)
            bcov = tbmax <= q_blk
            gsum = np.bincount(t["bgroup"], weights=t["bw"] * bcov, minlength=t["G"])
            draws["cov_blk_ge"].append(float(gsum[t["gcount"] > 0].mean()))
            okg = t["gcount"] > 0
            cl = t["clab"][okg]
            draws.setdefault("cov_blk_ce", []).append(float(np.mean(np.bincount(cl, weights=gsum[okg])[np.bincount(cl) > 0]
                                                                    / np.bincount(cl)[np.bincount(cl) > 0])))
            for k, (codes, labs) in st.items():
                sacc[k].append(strat_cov(t, cov, codes, len(labs)))
        res = dict(draws={k: summarize(v) for k, v in draws.items()}, strata={}, matched=matched(t, stt, a.alpha))
        for k, (codes, labs) in st.items():
            ent = np.mean([x[0] for x in sacc[k]], 0)
            ge = np.nanmean([x[1] for x in sacc[k]], 0)
            ge_sd = np.nanstd([x[1] for x in sacc[k]], 0)
            n, ng = sacc[k][0][2], sacc[k][0][3]
            res["strata"][k] = {lab: dict(cov_entry=float(ent[i]), cov_ge=float(ge[i]), cov_ge_drawsd=float(ge_sd[i]),
                                          n_entries=int(n[i]), n_groups=int(ng[i]))
                                for i, lab in enumerate(labs) if n[i] > 0}
        out[h] = res
        d = res["draws"]
        print(f"{h:8s} px cov ge {d['cov_ge']['mean']:.3f} [p5 {d['cov_ge']['p05']:.3f}, p95 {d['cov_ge']['p95']:.3f}] "
              f"entry {d['cov_entry']['mean']:.3f}  blk ge {d['cov_blk_ge']['mean']:.3f}  B11 {d['cov_ge_B11']['mean']:.3f} "
              f"B12 {d['cov_ge_B12']['mean']:.3f}  ce {d['cov_ce']['mean']:.3f}  width e/ge {1e3 * d['width_entry']['mean']:.1f}/{1e3 * d['width_ge']['mean']:.1f}  "
              f"IS e/ge {1e3 * d['is_entry']['mean']:.1f}/{1e3 * d['is_ge']['mean']:.1f}  grp<0.8 {d['grp_lt80']['mean']:.3f}  "
              f"matched-entry width {1e3 * res['matched']['entry']['width_entry']:.1f} IS {1e3 * res['matched']['entry']['is_entry']:.1f}",
              flush=True)
    n_units = len(units)
    meta = dict(run=a.run, cal=a.cal, test=a.test, alpha=a.alpha, draws=a.draws, abstain=a.abstain,
                n_cal_groups=int((c["gcount"] > 0).sum()), n_test_groups=int((t["gcount"] > 0).sum()),
                n_test_entries=int(len(t["x"])), cal_unit=a.cal_unit, cluster=c["cname"], cal_boot=a.cal_boot,
                n_cal_units=int(n_units), n_cal_clusters=int(len(groups_of)),
                n_test_clusters=int(len(np.unique(t["clab"][t["gcount"] > 0]))),
                quantile_rank=int(np.ceil((n_units + 1) * (1 - a.alpha))), quantile_granularity=1.0 / (n_units + 1),
                draws_are="conditional on the fixed calibration dataset" if not a.cal_boot else
                "calibration clusters/groups resampled per draw",
                target_estimand=("ge: group-equal (group uniformly, then a unit within it)" if a.cal_unit == "group" else
                                 "ce: cluster-equal hierarchical (cluster uniformly, then a group, then a unit)"),
                raw_spec=a.raw_spec, raw_counts_cal=c["raw_counts"], raw_counts_test=t["raw_counts"])
    sfx = ("" if a.cal_unit == "group" else f"_cu{c['cname']}") + ("_calboot" if a.cal_boot else "")
    fn = f"{ROOT}/runs/{a.run}/confdetail_{a.test}_cal{a.cal}{'_abst' if a.abstain else ''}{sfx}.json"
    json.dump(dict(meta=meta, heads=out), open(fn, "w"), indent=1)
    print("wrote", fn)


if __name__ == "__main__":
    main()
