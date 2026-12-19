"""Chip index, in-memory store, and torch datasets.

A chip is (group, date, quadrant): 9x256x256 reflectance (float32, physical units) plus a
validity map V (SCL not in {shadow, cloud, cirrus, snow}). Masks D come from gaps.py.
"""
import os, json, glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import gaps

from ..config import SENSOR, BANDS, NB, SWIR, NIR, RED, RAW_DIR, SUFFIX, INDEX_SUFFIX

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", RAW_DIR)
MAN = os.path.join(ROOT, "data", "manifest")
SCL_BAD = [3, 8, 9, 10, 11]
MAX_WATER = 0.5  # primary clear-land benchmark: chips with <= 50% water


def build_modis_index(seed=0):
    """MODIS: one chip per file (group = chip location within a tile). Splits by whole MODIS tile (~1100 km);
    tiles whose chips are mostly in South America form the geographic challenge split."""
    import geopandas as gpd
    from pyproj import Transformer
    from .manifest import AUX, SPLIT_P, CHALLENGE_CONTINENT
    rows = []
    for f in sorted(glob.glob(os.path.join(RAW, "m*__*.npz"))):
        z = np.load(f)
        m = json.loads(str(z["meta"]))
        rows.append(dict(file=os.path.basename(f), group_id=m["group_id"], date_idx=0, quad=0, period=m["period"],
                         datetime=m["period"], item=m["terra"], aqua_item=m["aqua"], tile=f"h{m['h']:02d}v{m['v']:02d}",
                         h=m["h"], v=m["v"], row0=m["row0"], col0=m["col0"], water=float(z["water"].mean()),
                         aqua_b6_fill=float(z["aqua_b6_fill"].mean()), bad=np.nan))
    df = pd.DataFrame(rows)
    pix, x0, y0 = 463.312716525, -20015109.354, 10007554.677
    x = x0 + (df.h * 2400 + df.col0 + 128) * pix
    y = y0 - (df.v * 2400 + df.row0 + 128) * pix
    tr = Transformer.from_crs("+proj=sinu +R=6371007.181 +nadgrids=@null +wktext", "EPSG:4326", always_xy=True)
    df["lon"], df["lat"] = tr.transform(x.values, y.values)
    countries = gpd.read_file(f"zip://{AUX}/ne_50m_admin0.zip")[["CONTINENT", "geometry"]]
    pts = gpd.GeoDataFrame(df[["lon", "lat"]], geometry=gpd.points_from_xy(df.lon, df.lat), crs="EPSG:4326")
    j = gpd.sjoin_nearest(pts, countries, how="left")
    df["continent"] = j[~j.index.duplicated()].CONTINENT.values
    tiles = sorted(df.tile.unique())
    sa_share = df.groupby("tile").continent.apply(lambda s: (s == CHALLENGE_CONTINENT).mean())
    rng = np.random.default_rng(seed + 7)
    names, probs = list(SPLIT_P), np.array(list(SPLIT_P.values()))
    split = {t: ("geo" if sa_share[t] > 0.5 else rng.choice(names, p=probs / probs.sum())) for t in tiles}
    df["split"] = df.tile.map(split)
    df["primary"] = df.water <= MAX_WATER
    df.to_csv(os.path.join(MAN, f"chips{INDEX_SUFFIX}.csv"), index=False)
    return df


def build_chip_index():
    if SENSOR.startswith("modis"):
        return build_modis_index()
    groups = pd.read_csv(os.path.join(MAN, "groups.csv")).set_index("group_id")
    rows = []
    for f in sorted(glob.glob(os.path.join(RAW, "g*.npz"))):
        gid = os.path.basename(f)[:-4]
        if gid.endswith(".tmp"):
            continue
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        for d, dm in enumerate(meta["dates"]):
            for q in range(4):
                if not dm["chip_ok"][q]:
                    continue
                if SENSOR == "s2":
                    qa = dm["chip_qa"][q]
                    extra = dict(tile=dm["tile"], baseline=dm["baseline"], water=qa["water"], bad=qa["bad"])
                else:
                    extra = dict(tile="%s/%s" % tuple(dm["pathrow"]), baseline="C2L2", water=dm["water"][q], bad=np.nan)
                rows.append(dict(group_id=gid, date_idx=d, quad=q, datetime=dm["datetime"], item=dm["item"], **extra,
                                 split=groups.loc[gid, "split"], continent=groups.loc[gid, "CONTINENT"],
                                 lon=groups.loc[gid, "lon"], lat=groups.loc[gid, "lat"]))
    df = pd.DataFrame(rows)
    df["primary"] = df.water <= MAX_WATER
    df.to_csv(os.path.join(MAN, f"chips{SUFFIX}.csv"), index=False)
    return df


def load_modis_chips(df, workers=32):
    """MODIS: X from Terra (SENSOR=modis) or Aqua (modis_aqua*); V = that sensor's validity; S water->6 else 4.
    modis_aquax: Aqua b6 dead-detector pixels carry Terra b6 (same 8-day period) as reference; V requires both valid."""
    from concurrent.futures import ThreadPoolExecutor
    N = len(df)
    X = np.empty((N, NB, 256, 256), np.float32)
    V = np.empty((N, 256, 256), bool)
    S = np.empty((N, 256, 256), np.uint8)
    src, val = ("terra", "valid_terra") if SENSOR == "modis" else ("aqua", "valid_aqua")
    files = df.file.values

    def work(i):
        z = np.load(os.path.join(RAW, files[i]))
        a = z[src].astype(np.float32)
        V[i] = z[val]
        if SENSOR == "modis_aquax":
            dead = z["aqua_b6_fill"]
            a[5][dead] = z["terra"][5][dead]
            V[i] &= z["valid_terra"]
        a[a <= -28672] = 0.0  # fill (Aqua b6 dead detectors): placeholder, never used (masked)
        X[i] = a * 1e-4
        S[i] = np.where(z["water"], 6, 4)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, range(N)))
    return X, V, S


def load_modis_patterns(df):
    """Aqua band-6 dead-detector fill per chip (True = missing), where the other Aqua bands are valid."""
    P = np.zeros((len(df), 256, 256), bool)
    for i, f in enumerate(df.file.values):
        P[i] = np.load(os.path.join(RAW, f))["aqua_b6_fill"]
    return P, P.any((1, 2))


def load_chips(df, workers=32):
    if SENSOR.startswith("modis"):
        return load_modis_chips(df, workers)
    """Return float32 X [N,NB,256,256] (reflectance), bool V [N,256,256], uint8 class map S [N,256,256]
    (S2: SCL; L7: 6 = water else 4)."""
    from concurrent.futures import ThreadPoolExecutor
    N = len(df)
    X = np.empty((N, NB, 256, 256), np.float32)
    V = np.empty((N, 256, 256), bool)
    S = np.empty((N, 256, 256), np.uint8)
    by_g = df.reset_index(drop=True).groupby("group_id").indices

    def work(item):
        gid, idx = item
        z = np.load(os.path.join(RAW, f"{gid}.npz"))
        refl = z["refl"]
        if SENSOR == "s2":
            scl = z["scl"]
        else:
            valid, water = z["valid"], z["water"]
        for i in idx:
            r = df.iloc[i]
            qi, qj = divmod(int(r.quad), 2)
            sl = (slice(qi * 256, qi * 256 + 256), slice(qj * 256, qj * 256 + 256))
            X[i] = refl[int(r.date_idx)][:, sl[0], sl[1]].astype(np.float32) * 1e-4
            if SENSOR == "s2":
                S[i] = scl[int(r.date_idx)][sl]
                V[i] = ~np.isin(S[i], SCL_BAD)
            else:
                S[i] = np.where(water[int(r.date_idx)][sl], 6, 4)
                V[i] = valid[int(r.date_idx)][sl]

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, by_g.items()))
    return X, V, S


def load_slc_patterns(df):
    """L7 only: real SLC-off gap pattern (True = gap) per chip from the group's SLC-off scene; has[N]."""
    N = len(df)
    P = np.zeros((N, 256, 256), bool)
    has = np.zeros(N, bool)
    for gid, idx in df.reset_index(drop=True).groupby("group_id").indices.items():
        z = np.load(os.path.join(RAW, f"{gid}.npz"))
        if "off_fill" not in z.files:
            continue
        f = z["off_fill"]
        for i in idx:
            qi, qj = divmod(int(df.iloc[i].quad), 2)
            P[i] = f[qi * 256:qi * 256 + 256, qj * 256:qj * 256 + 256]
            has[i] = P[i].any()
    return P, has


def band_stats(X, V):
    """Per-band mean/std over valid pixels (fit split only)."""
    mean = np.array([X[:, b][V].mean() for b in range(X.shape[1])], np.float32)
    std = np.array([X[:, b][V].std() for b in range(X.shape[1])], np.float32)
    return mean, std


class ChipStore:
    """Memory-resident chips for one or more splits (cached as .npy for fast reload)."""

    def __init__(self, splits, primary_only=True, cache=True, mmap=True):
        idx = pd.read_csv(os.path.join(MAN, f"chips{INDEX_SUFFIX}.csv"))
        idx = idx[idx.split.isin(splits)]
        if primary_only:
            idx = idx[idx.primary]
        self.df = idx.reset_index(drop=True)
        key = "_".join(sorted(splits)) + ("_p" if primary_only else "_all") + SUFFIX
        cx, cv, cs, cd = (os.path.join(MAN, f"cache_{key}_{s}") for s in ("X.npy", "V.npy", "S.npy", "df.csv"))
        if cache and os.path.exists(cs) and os.path.exists(cd) and pd.read_csv(cd).equals(self.df):
            mm = "r" if mmap else None
            self.X = np.load(cx, mmap_mode=mm)
            self.V = np.load(cv, mmap_mode=mm)
            self.S = np.load(cs, mmap_mode=mm)
        else:
            self.X, self.V, self.S = load_chips(self.df)
            if cache:
                np.save(cx, self.X)
                np.save(cv, self.V)
                np.save(cs, self.S)
                self.df.to_csv(cd, index=False)
        self.group_codes = pd.factorize(self.df.group_id)[0]
        self.P = self.has_real = self.VB = None
        if SENSOR == "l7":
            self.P, self.has_real = load_slc_patterns(self.df)
        elif SENSOR.startswith("modis"):
            self.P, self.has_real = load_modis_patterns(self.df)
            if SENSOR == "modis_aqua":
                self.VB = ~self.P  # band-6 validity in the genuinely defective Aqua product
            # pseudo-dead donors: the dead-detector pattern of the same location in another 8-day period,
            # else of another chip in the same MODIS tile (similar scan geometry), else any other chip
            loc, tile = self.df.group_id.values, self.df.tile.values
            ok = np.where(self.has_real)[0]
            self.pseudo_src = []
            for i in range(len(self.df)):
                for c in (ok[(loc[ok] == loc[i]) & (ok != i)], ok[(tile[ok] == tile[i]) & (ok != i)], ok[ok != i]):
                    if len(c):
                        break
                self.pseudo_src.append(c)

    def __len__(self):
        return len(self.df)


def get_stats():
    p = os.path.join(MAN, f"band_stats{INDEX_SUFFIX}.json")
    s = json.load(open(p))
    return np.array(s["mean"], np.float32), np.array(s["std"], np.float32)


def augment_x(x, k, fl):
    x = torch.rot90(x, k, (-2, -1))
    return x.flip(-1) if fl else x


def fetch_x(batch, store, dev):
    """Gather reflectance for a lazily collated batch (main process) and apply its augmentation."""
    if "x" in batch:
        return batch["x"].to(dev, non_blocking=True)
    idx = batch["idx"].numpy()
    if os.environ.get("EVIREST_GPU_STORE") == "1":  # whole store resident on the GPU (small stores; same values)
        xg = getattr(store, "_xg", None)
        if xg is None or getattr(store, "_xg_dev", None) != str(dev):
            store._xg = xg = torch.from_numpy(np.ascontiguousarray(store.X)).to(dev)
            store._xg_dev = str(dev)
        x = xg[torch.as_tensor(idx, device=xg.device)]
    else:
        x = torch.from_numpy(np.stack([store.X[i] for i in idx])).to(dev, non_blocking=True)
    aug = batch["aug"].tolist()
    if any(a[0] or a[1] for a in aug):
        x = torch.stack([augment_x(x[j], k, fl) for j, (k, fl) in enumerate(aug)])
    batch["x"] = x
    return x


class MaskedChips(Dataset):
    """Yields (X[NB,H,W], V[H,W], D[2,H,W]) with masks drawn from a spec.

    seed_base=None -> fresh random masks every epoch (training);
    otherwise mask seed = seed_base + 1000*idx + rep (fixed, reproducible evaluation).
    """

    def __init__(self, store, spec=gaps.PRIMARY, seed_base=None, reps=1, augment=False, mask_kw=None,
                 with_geom=False, real_mask=None, index=None, lazy_x=True, fixed_seed=None):
        self.s, self.spec, self.seed_base, self.reps, self.augment = store, spec, seed_base, reps, augment
        self.mask_kw = mask_kw or {}
        self.with_geom = with_geom
        # None | 'swir' | 'allband' (L7 SLC-off) | 'swir1' (MODIS: the chip's own Aqua b6 dead-detector pattern,
        # b6 only) | 'pseudo' (genuine Aqua: a donor chip's dead-detector pattern placed on this chip's working
        # detectors, b6 only) | 'mix_swir1' / 'mix_pseudo' (training: p = 0.5, else spec masks)
        self.real_mask = real_mask
        if real_mask in ("pseudo", "mix_pseudo"):
            assert SENSOR == "modis_aqua", "pseudo-dead targets live on the genuine Aqua product"
        if SENSOR == "modis_aquax":  # Terra reference sits at dead-detector pixels: they must always be hidden
            assert real_mask == "swir1", "modis_aquax is only valid with real_mask='swir1'"
        self.index = np.arange(len(store)) if index is None else np.asarray(index)  # chip subset
        # lazy_x: workers return masks/indices/aug params only; reflectance is gathered in the main
        # process (fetch_x) -> keeps /dev/shm traffic tiny (container shm is 2 GB)
        self.lazy_x = lazy_x
        self.fixed_seed = fixed_seed  # same mask for every chip (figures / controlled comparisons)

    def __len__(self):
        return len(self.index) * self.reps

    def __getitem__(self, i):
        ci, rep = divmod(i, self.reps)
        ci = int(self.index[ci])
        x = self.s.X[ci]
        v = self.s.V[ci]
        if self.fixed_seed is not None:
            seed = int(self.fixed_seed)
        elif self.seed_base is None:
            seed = int(np.random.randint(0, 2**31 - 1))
        else:
            seed = self.seed_base + 1000 * ci + rep
        use_real = self.real_mask == "swir1"
        use_pseudo = self.real_mask == "pseudo"
        if self.real_mask == "mix_swir1":  # training mixture: own chip's real b6 pattern (p = 0.5) or spec masks
            use_real = np.random.default_rng(seed + 7).random() < 0.5
        if self.real_mask == "mix_pseudo":
            use_pseudo = np.random.default_rng(seed + 7).random() < 0.5
        if use_real:
            gap = np.array(self.s.P[ci])
            d = np.stack([~gap, np.ones_like(gap)])
            info = dict(family="slc", bandset="b11", width=-1)
        elif use_pseudo:  # targets = donor's dead pattern on working detectors (T = v & VB & ~d)
            src = self.s.pseudo_src[ci]
            gap = np.array(self.s.P[int(src[np.random.default_rng(seed + 11).integers(len(src))])])
            d = np.stack([~gap, np.ones_like(gap)])
            info = dict(family="pseudo", bandset="b11", width=-1)
        elif self.real_mask in ("swir", "allband"):
            gap = np.array(self.s.P[ci])
            d = np.stack([~gap, ~gap])
            info = dict(family="slc", bandset="same", width=-1)
        else:
            d, info = gaps.sample_mask(seed, self.spec, **self.mask_kw)
        v = torch.from_numpy(np.array(v))
        d = torch.from_numpy(d)
        k, fl = 0, 0
        if self.augment:
            k = int(np.random.randint(4))
            fl = int(np.random.rand() < 0.5)
            v = torch.rot90(v, k, (0, 1))
            if fl:
                v = v.flip(1)
            if info["family"] in ("slc", "pseudo"):  # real patterns live in the chip frame: rotate with the chip
                d = torch.rot90(d, k, (1, 2))
                if fl:
                    d = d.flip(2)
        out = dict(v=v, d=d, idx=ci, seed=seed, family=info["family"], bandset=info["bandset"],
                   width=info.get("width", -1), rep=rep, aug=torch.tensor([k, fl]))
        if not self.lazy_x:
            out["x"] = augment_x(torch.from_numpy(np.array(x)), k, fl)
        if self.real_mask == "allband":
            out["dguide"] = d[0].clone()
        sw = v.numpy()[None] & d.numpy()
        if self.s.VB is not None:  # per-band validity (Aqua b6 dead detectors), in the chip frame like x
            vb = torch.from_numpy(np.stack([np.array(self.s.VB[ci]), np.ones((256, 256), bool)]))
            vb = torch.rot90(vb, k, (1, 2))
            if fl:
                vb = vb.flip(2)
            out["vb"] = vb
            sw = sw & vb.numpy()
        if self.with_geom:  # compact CPU part only; finished on GPU (pipeline.frozen_step)
            from ..evidence.geometry import geometry_compact
            out["geomc"] = torch.from_numpy(geometry_compact(sw).astype(np.int16))
        return out


if __name__ == "__main__":
    df = build_chip_index()
    print(df.groupby("split").agg(chips=("group_id", "size"), groups=("group_id", "nunique"),
                                  primary=("primary", "sum")))
    fit = ChipStore(["fit"])
    mean, std = band_stats(fit.X, fit.V)
    json.dump(dict(bands=BANDS, mean=mean.tolist(), std=std.tolist(), n_chips=len(fit)),
              open(os.path.join(MAN, f"band_stats{INDEX_SUFFIX}.json"), "w"), indent=1)
    print("mean", mean, "\nstd", std)
