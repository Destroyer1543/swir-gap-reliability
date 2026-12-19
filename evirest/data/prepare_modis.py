"""MODIS MOD09A1 (Terra) / MYD09A1 (Aqua) 8-day 500 m surface reflectance, paired on identical windows.

Real SWIR-only detector defect: Aqua MODIS band 6 (1.64 um) has 15/20 dead or noisy detectors; in MYD09A1
these appear as fill (-28672) stripes while bands 1-5 and 7 are valid. Terra band 6 is intact.

Per (tile, 8-day period): QA-screen 81 candidate 256x256 chips (9x9 grid) using Terra and Aqua state flags,
keep up to N_CHIPS clear land chips, store Terra and Aqua bands (config order b3,b4,b1,b5,b2,b6,b7),
validity masks, water mask and the Aqua band-6 dead-detector fill mask (fill where the other Aqua bands are valid).
Group = chip location (tile h,v + chip row/col); all dates of a location stay together.
"""
import os, re, json, time, sys
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

from .prepare import stac_client, retry, read_window, ROOT

RAW = os.path.join(ROOT, "data", "raw_modis")
BANDS = ["sur_refl_b03", "sur_refl_b04", "sur_refl_b01", "sur_refl_b05", "sur_refl_b02", "sur_refl_b06", "sur_refl_b07"]
FILL = -28672
CH, GRID, OFF = 256, 9, 48
N_CHIPS = 8
# 8-day composite start dates (YYYY-DOY, DOY = 1 + 8k), seasons across 2019-2022
PERIODS = ["2020-081", "2020-177", "2020-265", "2020-353", "2021-129", "2021-225",
           "2019-049", "2019-145", "2019-241", "2019-321", "2021-305", "2022-169"]


def doy_to_range(p):
    y, d = map(int, p.split("-"))
    t0 = pd.Timestamp(year=y, month=1, day=1) + pd.Timedelta(days=d - 1)
    return f"{t0:%Y-%m-%d}/{t0 + pd.Timedelta(days=7):%Y-%m-%d}"


def state_ok(st):
    """MOD09 500 m state: cloud state bits0-1 == 0 (clear), shadow bit2 == 0, land/water bits3-5,
    internal cloud bit10 == 0, MOD35 snow bit12 == 0, internal snow bit15 == 0."""
    st = st.astype(np.int64)
    clear = ((st & 0b11) == 0) & (((st >> 2) & 1) == 0) & (((st >> 10) & 1) == 0) & \
            (((st >> 12) & 1) == 0) & (((st >> 15) & 1) == 0)
    lw = (st >> 3) & 0b111
    water = (lw == 0) | (lw >= 3)  # shallow ocean / inland water / deep ocean classes
    return clear, water


def list_items(period):
    cat = retry(stac_client)
    rng = doy_to_range(period)
    out = {}
    for plat in ("terra", "aqua"):
        items = retry(lambda: list(cat.search(collections=["modis-09A1-061"], datetime=rng,
                                              query={"platform": {"eq": plat}}, max_items=2000).items()))
        for it in items:
            m = re.search(r"A(\d{7})\.h(\d\d)v(\d\d)", it.id)
            if m is None or f"{m.group(1)[:4]}-{m.group(1)[4:]}" != period:
                continue
            out.setdefault((int(m.group(2)), int(m.group(3))), {})[plat] = it
    return {k: v for k, v in out.items() if len(v) == 2 and 2 <= k[1] <= 15}


def process(args):
    import planetary_computer
    (h, v), items, period = args
    tag = f"h{h:02d}v{v:02d}_{period}"
    if os.path.exists(os.path.join(RAW, "done", tag)):
        return tag, "skip"
    t, a = planetary_computer.sign(items["terra"]), planetary_computer.sign(items["aqua"])
    st_t = retry(lambda: read_window(t.assets["sur_refl_state_500m"].href, 0, 0, 2400))
    st_a = retry(lambda: read_window(a.assets["sur_refl_state_500m"].href, 0, 0, 2400))
    ct, wt = state_ok(st_t)
    ca, _ = state_ok(st_a)
    cands = []
    for i in range(GRID):
        for j in range(GRID):
            r0, c0 = OFF + i * CH, OFF + j * CH
            sl = (slice(r0, r0 + CH), slice(c0, c0 + CH))
            if ct[sl].mean() >= 0.98 and ca[sl].mean() >= 0.90 and wt[sl].mean() <= 0.3:
                cands.append((i, j))
    rng = np.random.default_rng(h * 1000 + v * 10 + int(period[-3:]))
    rng.shuffle(cands)
    cands = cands[:N_CHIPS]
    n = 0
    pool = ThreadPoolExecutor(8)
    for i, j in cands:
        r0, c0 = OFF + i * CH, OFF + j * CH
        try:
            ft = {b: pool.submit(retry, lambda hr=t.assets[b].href: read_window(hr, c0, r0, CH)) for b in BANDS}
            fa = {b: pool.submit(retry, lambda hr=a.assets[b].href: read_window(hr, c0, r0, CH)) for b in BANDS}
            T = np.stack([ft[b].result() for b in BANDS]).astype(np.int16)
            A = np.stack([fa[b].result() for b in BANDS]).astype(np.int16)
        except Exception:
            continue
        sl = (slice(r0, r0 + CH), slice(c0, c0 + CH))
        vt = ct[sl] & (T != FILL).all(0)
        other_a = np.delete(A, 5, axis=0)
        va = ca[sl] & (other_a != FILL).all(0)          # Aqua guidance + b7 valid
        aqua_b6_fill = va & (A[5] == FILL)               # dead-detector fill where other bands are valid
        if vt.mean() < 0.98:
            continue
        gid = f"m{h:02d}{v:02d}_{i}{j}"
        fn = os.path.join(RAW, f"{gid}__{period}.npz")
        np.savez(fn, terra=T, aqua=A, valid_terra=vt, valid_aqua=va, aqua_b6_fill=aqua_b6_fill,
                 water=wt[sl], meta=json.dumps(dict(group_id=gid, h=h, v=v, i=i, j=j, period=period,
                                                    terra=t.id, aqua=a.id, row0=r0, col0=c0)))
        n += 1
    pool.shutdown()
    os.makedirs(os.path.join(RAW, "done"), exist_ok=True)
    open(os.path.join(RAW, "done", tag), "w").write(str(n))
    return tag, f"ok {n}/{len(cands)}"


def main():
    os.makedirs(RAW, exist_ok=True)
    nworkers = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    jobs = []
    for p in PERIODS:
        its = retry(lambda: list_items(p))
        print(p, "tile pairs", len(its), flush=True)
        jobs += [(k, v, p) for k, v in its.items()]
    t0 = time.time()
    with ProcessPoolExecutor(nworkers) as ex:
        futs = {ex.submit(process, j): j for j in jobs}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                tag, msg = f.result()
            except Exception as e:
                tag, msg = str(futs[f][0]), "ERR " + repr(e)[:150]
            print(f"[{n}/{len(jobs)} {time.time() - t0:.0f}s] {tag} {msg}", flush=True)


if __name__ == "__main__":
    main()
