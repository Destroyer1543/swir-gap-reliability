"""Reliability, calibration, and statistics on evaluation dumps.

Conventions
- An entry = one hidden SWIR coordinate (chip, rep, band, r, c) in the central region.
- "retained fraction" = selective use; "coverage" = interval inclusion.
- Inference unit = spatial group; cluster bootstrap resamples groups.
"""
import json
import numpy as np
import pandas as pd

RET = np.linspace(0.5, 1.0, 51)


def BANDS_PRESENT(d):
    """SWIR bands with hidden entries (both normally; one for single-band real defects, e.g. MODIS b6)."""
    return [b for b in (0, 1) if np.any(d["band"] == b)]
RET_REPORT = [1.0, 0.95, 0.9, 0.8, 0.5]


def load_dump(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files if k != "meta"}
    meta = json.loads(str(z["meta"]))
    chips = pd.DataFrame(meta["chips"])
    d["group"] = pd.factorize(chips.group_id)[0][d["chip"]]
    d["_groups"] = pd.factorize(chips.group_id)[1]
    d["_chips"] = chips
    d["_meta"] = meta
    return d


def nd(n, s):
    return (n - s) / (n + s)


# ---------------------------------------------------------------- selective risk
def risk_curve(err, score, ret=RET, rng=None):
    """MAE of the retained set when keeping the lowest-score fraction `ret` (ties broken randomly)."""
    n = len(err)
    if n == 0:
        return np.full(len(ret), np.nan)
    rng = rng or np.random.default_rng(0)
    perm = rng.permutation(n)
    o = perm[np.argsort(score[perm], kind="stable")]
    cm = np.cumsum(err[o], dtype=np.float64) / np.arange(1, n + 1)  # float64: float32 drifts over 1e7 entries
    k = np.clip(np.ceil(ret * n).astype(int) - 1, 0, n - 1)
    return cm[k]


def aurc(curve, ret=RET):
    return float(np.trapezoid(curve, ret) / (ret[-1] - ret[0]))


def selective_table(d, err_key, scores, band_eq=True):
    """Pooled risk-retention per score; equal-weight average over bands. Returns dict name->curve."""
    out = {}
    for name, s in scores.items():
        curves = []
        for b in BANDS_PRESENT(d):
            m = d["band"] == b
            curves.append(risk_curve(d[err_key][m], s[m]))
        out[name] = np.mean(curves, 0)
    return out


# ---------------------------------------------------------------- bootstrap
def cluster_bootstrap(stat_fn, groups, n_boot=1000, seed=0):
    """stat_fn(index_array) -> dict of floats. Resample groups with replacement."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    order = np.argsort(groups, kind="stable")
    gs = groups[order]
    starts = np.searchsorted(gs, ug)
    ends = np.searchsorted(gs, ug, side="right")
    point = stat_fn(np.arange(len(groups)))
    samples = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([order[starts[g]:ends[g]] for g in pick])
        samples.append(stat_fn(idx))
    keys = point.keys()
    res = {}
    for k in keys:
        v = np.array([s[k] for s in samples])
        res[k] = dict(est=point[k], lo=float(np.nanpercentile(v, 2.5)), hi=float(np.nanpercentile(v, 97.5)),
                      p_le0=float(np.mean(v <= 0)), se=float(np.nanstd(v, ddof=1)))
    return res


# ---------------------------------------------------------------- conformal
def spatial_clusters(d):
    """Spatial cluster per group (the split-construction unit): S2 2-degree macro-cell, MODIS whole tile;
    falls back to the group itself (e.g. sensors without a macro-cell table)."""
    gids = np.asarray(d["_groups"])
    ch = d["_chips"]
    if "tile" in ch.columns and str(ch.tile.iloc[0]).startswith("h"):
        t = ch.drop_duplicates("group_id").set_index("group_id").tile.loc[gids].values
        return pd.factorize(t)[0], "tile"
    try:
        meta = pd.read_csv("/root/sate/data/manifest/groups.csv").set_index("group_id").loc[gids]
        return pd.factorize(meta.macro.values)[0], "macro2deg"
    except KeyError:
        return np.arange(len(gids)), "group"


def conformal_q(scores, alpha):
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return float(np.sort(scores)[k - 1])


def sample_units(d, kind, seed, per_group=1, block=16):
    """Calibration/evaluation units, sampled from availability only (never from errors).

    kind='block': per group pick (chip, rep) uniformly, then one 16x16 aligned block containing
                  >=1 hidden entry; unit = all hidden entries in that block.
    kind='pixel': per group pick one hidden entry uniformly.
    Returns list of index arrays (into the entry arrays) and the group of each unit.
    """
    rng = np.random.default_rng(seed)
    g = d["group"]
    assert d["rep"].max() < 16, "chip-replicate code chip*16+rep needs < 16 replicates"
    cr = d["chip"].astype(np.int64) * 16 + d["rep"]
    blk = (d["r"].astype(np.int64) // block) * (128 // block) + d["c"] // block
    units, ug = [], []
    order = np.argsort(g, kind="stable")
    gs = g[order]
    for gi in np.unique(g):
        idx = order[np.searchsorted(gs, gi):np.searchsorted(gs, gi, side="right")]
        for _ in range(per_group):
            if kind == "pixel":
                units.append(np.array([rng.choice(idx)]))
            else:
                crs = np.unique(cr[idx])
                c = rng.choice(crs)
                sub = idx[cr[idx] == c]
                bl = rng.choice(np.unique(blk[sub]))
                units.append(sub[blk[sub] == bl])
            ug.append(gi)
    return units, np.array(ug)


def unit_scores(err_abs, scale, units):
    return np.array([np.max(err_abs[u] / scale[u]) for u in units])


def interval_score(lo, hi, y, alpha):
    """Winkler/Gneiting interval score (lower is better)."""
    return (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)


def calibrate_and_test(cal, test, scale_key, err_key="err", alphas=(0.1, 0.05), seed=0, test_units_per_group=20):
    """Fit block- and pixel-level conformal q on cal; evaluate on test units.

    Returns dict with q, coverage (mean over test groups of per-group unit coverage), mean width.
    """
    res = {}
    for kind in ("block", "pixel"):
        cu, _ = sample_units(cal, kind, seed=seed + 1)
        sc = unit_scores(cal[err_key], cal[scale_key], cu)
        tu, tg = sample_units(test, kind, seed=seed + 2, per_group=test_units_per_group)
        ts = unit_scores(test[err_key], test[scale_key], tu)
        for a in alphas:
            q = conformal_q(sc, a)
            cov_u = (ts <= q).astype(float)
            # group-averaged coverage
            dfc = pd.DataFrame(dict(g=tg, c=cov_u))
            gcov = dfc.groupby("g").c.mean()
            width = 2 * q * test[scale_key]  # pixel interval widths over all test entries
            res[f"{kind}_{int(100 * (1 - a))}"] = dict(
                q=q, coverage=float(gcov.mean()), coverage_se=float(gcov.std() / np.sqrt(len(gcov))),
                width_mean=float(np.mean(width)), width_median=float(np.median(width)), n_cal=len(sc))
            if kind == "pixel":
                y, m = test["x"], test["xhat"]
                isc = interval_score(m - q * test[scale_key], m + q * test[scale_key], y, a)
                res[f"{kind}_{int(100 * (1 - a))}"]["interval_score"] = float(np.mean(isc))
                res[f"{kind}_{int(100 * (1 - a))}"]["pixel_cov_all"] = float(
                    np.mean(np.abs(y - m) <= q * test[scale_key]))
    return res


# ---------------------------------------------------------------- fast paired cluster bootstrap
def presort(d, scores, err_key="err"):
    """Per score and band: (group index of entries in ascending-score order, errors in that order)."""
    ug, ginv = np.unique(d["group"], return_inverse=True)
    pre = {}
    for n, s in scores.items():
        pre[n] = []
        for b in BANDS_PRESENT(d):
            m = np.where((d["band"] == b) & ~np.isnan(d[err_key]))[0]
            perm = np.random.default_rng(0).permutation(len(m))
            o = m[perm[np.argsort(s[m][perm], kind="stable")]]
            pre[n].append((ginv[o], d[err_key][o]))
    return pre, len(ug)


def weighted_curve(pre_n, w, ret=RET):
    cs = []
    for gi, e in pre_n:
        ww = w[gi]
        cw, ce = np.cumsum(ww), np.cumsum(ww * e)
        k = np.clip(np.searchsorted(cw, ret * cw[-1]), 0, len(cw) - 1)
        cs.append(ce[k] / cw[k])
    return np.mean(cs, 0)


def boot_stats(d, scores, nboot=1000, seed=1, err_key="err"):
    """Bootstrap draws (row 0 = point estimate) of AURC0.5 and MAE@80 for every score.
    Returns dict name -> array [nboot+1, 2]. Groups resampled with replacement."""
    pre, G = presort(d, scores, err_key)
    rng = np.random.default_rng(seed)
    i80 = int(np.argmin(np.abs(RET - 0.8)))
    out = {n: np.zeros((nboot + 1, 2)) for n in scores}
    for bi in range(nboot + 1):
        w = np.ones(G) if bi == 0 else np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        for n in scores:
            c = weighted_curve(pre[n], w)
            out[n][bi] = (aurc(c), c[i80])
    return out


# ---------------------------------------------------------------- support-failure abstention (F1)
def support_mask(d):
    """Supported entries: spectral support available and the band has an available sample in the chip."""
    nodata = d["log_dist"] >= np.log1p(1023)
    return (d["fail"] == 0) & ~nodata


def subset(d, m):
    """Restrict every per-entry array of a dump dict to mask m (summaries/metadata untouched)."""
    n = len(d["x"])
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n and not k.startswith("summ_"):
            out[k] = v[m]
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------- binned cluster bootstrap (fast)
def binned_presort(d, score, ginv, G, values, K=4000):
    """Per band: split the ascending-score order (random tie-break, as risk_curve) into K equal-count bins and
    accumulate per-bin, per-group entry counts N [K,G] and value sums {name: [K,G]}. A group-weighted curve then
    costs two [K,G]@[G] products per band instead of a pass over all entries."""
    out = []
    for b in BANDS_PRESENT(d):
        m = np.where(d["band"] == b)[0]
        perm = np.random.default_rng(0).permutation(len(m))
        o = m[perm[np.argsort(score[m][perm], kind="stable")]]
        kb = (np.arange(len(o)) * K) // len(o)
        key = kb * G + ginv[o]
        N = np.bincount(key, minlength=K * G).reshape(K, G).astype(np.float64)
        V = {n: np.bincount(key, weights=np.asarray(v, np.float64)[o], minlength=K * G).reshape(K, G) for n, v in values.items()}
        out.append((N, V))
    return out


def binned_curve(pre, w, name, ret=RET):
    """Equal-band-weight selective mean of value `name` at retention fractions `ret` under group weights w
    (linear interpolation within the crossing bin)."""
    cs = []
    for N, V in pre:
        n, e = N @ w, V[name] @ w
        cn, ce = np.cumsum(n), np.cumsum(e)
        T = ret * cn[-1]
        k = np.clip(np.searchsorted(cn, T), 0, len(cn) - 1)
        pn = np.where(k > 0, cn[k - 1], 0.0)
        pe = np.where(k > 0, ce[k - 1], 0.0)
        frac = np.where(n[k] > 0, (T - pn) / np.maximum(n[k], 1e-12), 0.0)
        cs.append((pe + frac * e[k]) / np.maximum(T, 1e-12))
    return np.mean(cs, 0)


RAW_BASE = ("raw_dis", "raw_var", "raw_rm", "raw_audit")
RAW_SRC = {"raw_dis": ("local",), "raw_var": ("ev_var",), "raw_rm": ("ev_rm65", "ev_rm_fail65"), "raw_audit": ("ev_audit_med",),
           "raw_fit": ("local", "ev_var", "ev_rm65", "ev_rm_fail65", "ev_audit_med")}
FLOOR_MIN = 1e-6
FIT_EPS = 1e-4


def _raw_value(d, h):
    """Untrained raw value in reflectance units; NaN where undefined (failed re-mask window)."""
    if h == "raw_dis":  # |local PCA estimate - U-Net|
        return np.abs(d["local"] - d["xhat"]).astype(np.float64)
    from evirest.data.dataset import get_stats
    from evirest.config import SWIR
    sd = get_stats()[1][SWIR][d["band"]]
    if h == "raw_var":  # local-model conditional SD
        return np.sqrt(np.exp(d["ev_var"].astype(np.float64))) * sd
    if h == "raw_audit":  # median |error| of the local model on disjoint nearby audit spectra; 0 = no audit spectra
        r = (np.exp(d["ev_audit_med"].astype(np.float64)) - 1e-4) * sd
        r[r <= 0] = np.nan
        return r
    if h == "raw_rm":  # mean absolute re-mask audit error, 65-px window
        r = np.exp(d["ev_rm65"].astype(np.float64)) - 1e-4
        r[d["ev_rm_fail65"] > 0] = np.nan
        return r
    raise KeyError(h)


def fit_raw_spec(d, heads=RAW_BASE + ("raw_fit",)):
    """Frozen untrained-score specification, fitted on an INDEPENDENT split (dev) and reused unchanged for calibration and
    test (review round 4, RESEARCH.md §1.4g). Per band b: '<h>|<b>' = [floor, fill] with floor = max(5th percentile,
    FLOOR_MIN) and fill = median (for entries without a raw value); 'raw_fit|<b>' = OLS coefficients of
    log(|error| + FIT_EPS) on [1, log floored raw_dis, raw_var, raw_rm, raw_audit] (a low-capacity fitted mapping)."""
    spec = {}
    base = [h for h in RAW_BASE if all(k in d for k in RAW_SRC[h])]
    for h in base:
        r = _raw_value(d, h)
        for b in (0, 1):
            m = d["band"] == b
            if not m.any():
                continue
            if not np.isfinite(r[m]).any():
                raise ValueError(f"{h} band {b}: no finite raw value to fit the specification")
            spec[f"{h}|{b}"] = [max(float(np.nanpercentile(r[m], 5)), FLOOR_MIN), float(np.nanmedian(r[m]))]
    if "raw_fit" in heads and set(RAW_BASE) <= set(base):
        X = np.stack([np.log(_apply(d, h, spec)[0]) for h in RAW_BASE], 1)
        y = np.log(np.abs(d["xhat"] - d["x"]).astype(np.float64) + FIT_EPS)
        for b in (0, 1):
            m = d["band"] == b
            if not m.any():
                continue
            A = np.c_[np.ones(m.sum()), X[m]]
            coef, *_ = np.linalg.lstsq(A, y[m], rcond=None)
            spec[f"raw_fit|{b}"] = dict(feats=list(RAW_BASE), coef=[float(c) for c in coef])
    return spec


def _apply(d, h, spec):
    """Frozen spec -> scale (reflectance-like units) and per-band counts of floored / imputed entries."""
    out, cnt = np.empty(len(d["band"])), {}
    if h == "raw_fit":
        X = np.stack([np.log(_apply(d, k, spec)[0]) for k in RAW_BASE], 1)
        for b in (0, 1):
            m = d["band"] == b
            if m.any():
                out[m] = np.exp(np.c_[np.ones(m.sum()), X[m]] @ np.asarray(spec[f"raw_fit|{b}"]["coef"]))
        return out, cnt
    r = _raw_value(d, h)
    for b in (0, 1):
        m = d["band"] == b
        if not m.any():
            continue
        lo, fill = spec[f"{h}|{b}"]
        rb = r[m]
        nan = ~np.isfinite(rb)
        rb = np.where(nan, fill, rb)
        cnt[f"B{11 + b}"] = dict(n=int(m.sum()), imputed=int(nan.sum()), floored=int((rb < lo).sum()))
        out[m] = np.maximum(rb, lo)
    return out, cnt


def raw_scales(d, heads, spec):
    """Untrained scene-adaptive scales s_<h> from a frozen specification (fit_raw_spec on the dev split), calibrated
    downstream exactly like the heads. Returns per-score counts of floored and imputed entries."""
    counts = {}
    for h in heads:
        if not h.startswith("raw_"):
            continue
        d[f"s_{h}"], counts[h] = _apply(d, h, spec)
        assert np.isfinite(d[f"s_{h}"]).all() and (d[f"s_{h}"] > 0).all(), f"{h}: non-finite or non-positive scale"
    return counts


def load_raw_spec(run, tag):
    """tag -> runs/<run>/raw_spec_<tag>.json; 'otherrun/raw_spec_<tag>.json' -> that file (spec of another run)."""
    import json
    fn = f"/root/sate/runs/{tag}" if "/" in tag else f"/root/sate/runs/{run}/raw_spec_{tag}.json"
    return json.load(open(fn))["spec"]
