"""Landsat-7 ETM+ Collection 2 Level-2 footprints for the second-sensor replication.

Per group (same groups/splits as Sentinel-2): one WRS-2 path/row, a 512x512 window at 30 m.
  - SLC-on references (1999-07-01..2003-05-30): up to 2 dates from different quarters.
  - SLC-off (2003-06-01..2012-12-31): one low-cloud scene of the same path/row; its fill
    pattern provides real SLC gap geometry and its bands support genuine-gap case studies.
Bands: blue, green, red, nir08, swir16, swir22. Reflectance x 1e4 = (DN*scale + offset) * 1e4
(scale/offset from the asset raster:bands metadata), stored int16; DN = 0 -> fill.
"""
import os, json, time, sys
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

from .prepare import stac_client, retry, read_window, ROOT

RAW = os.path.join(ROOT, "data", "raw_l7")
BANDS = ["blue", "green", "red", "nir08", "swir16", "swir22"]
RADSAT_BIT = {"blue": 0, "green": 1, "red": 2, "nir08": 3, "swir16": 4, "swir22": 6}
WIN = 512
ON = "1999-07-01/2003-05-30"
OFF = "2003-06-01/2012-12-31"
N_DATES = 2
MAX_TRIES = 6
MAX_BAD = 0.02


def qa_valid(qa):
    """Valid = not fill, not dilated cloud/cloud/shadow/snow (bits 0,1,3,4,5)."""
    bad = (qa & (1 << 0)) | (qa & (1 << 1)) | (qa & (1 << 3)) | (qa & (1 << 4)) | (qa & (1 << 5))
    return bad == 0, (qa & 1) > 0, ((qa >> 7) & 1) > 0  # valid, fill, water


def choose(items, lon, lat):
    from pyproj import Transformer
    best = None
    for it in items:
        tr = it.properties["proj:transform"]
        shp = it.properties["proj:shape"]
        crs = it.properties.get("proj:code") or f"EPSG:{it.properties['proj:epsg']}"
        x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
        col, row = (x - tr[2]) / tr[0], (y - tr[5]) / tr[4]
        c0, r0 = int(round(col - WIN / 2)), int(round(row - WIN / 2))
        margin = min(c0, r0, shp[1] - (c0 + WIN), shp[0] - (r0 + WIN))
        pr = (it.properties["landsat:wrs_path"], it.properties["landsat:wrs_row"])
        if margin >= 0 and (best is None or margin > best[0]):
            best = (margin, pr)
    return best


def window_for(it, lon, lat):
    from pyproj import Transformer
    tr = it.properties["proj:transform"]
    crs = it.properties.get("proj:code") or f"EPSG:{it.properties['proj:epsg']}"
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    col, row = (x - tr[2]) / tr[0], (y - tr[5]) / tr[4]
    c0, r0 = int(round(col - WIN / 2)), int(round(row - WIN / 2))
    shp = it.properties["proj:shape"]
    ok = c0 >= 0 and r0 >= 0 and c0 + WIN <= shp[1] and r0 + WIN <= shp[0]
    return c0, r0, crs, tr, ok


def read_bands(it, c0, r0, pool):
    futs = {b: pool.submit(retry, lambda h=it.assets[b].href: read_window(h, c0, r0, WIN)) for b in
            BANDS + ["qa_pixel", "qa_radsat"]}
    raw = {b: f.result() for b, f in futs.items()}
    arrs, nod = [], np.zeros((WIN, WIN), bool)
    sat = np.zeros((WIN, WIN), bool)
    for b in BANDS:
        rb = it.assets[b].extra_fields["raster:bands"][0]
        a = raw[b].astype(np.float64)
        nod |= a == 0
        sat |= ((raw["qa_radsat"] >> RADSAT_BIT[b]) & 1) > 0
        arrs.append(np.clip(np.rint((a * rb["scale"] + rb["offset"]) * 1e4), -32768, 32767).astype(np.int16))
    valid, fill, water = qa_valid(raw["qa_pixel"].astype(np.int64))
    valid &= ~nod & ~sat
    return np.stack(arrs), valid, fill | nod, water


def process_group(row):
    import planetary_computer
    gid, lon, lat = row["group_id"], row["lon"], row["lat"]
    out = os.path.join(RAW, f"{gid}.npz")
    if os.path.exists(out) or os.path.exists(os.path.join(RAW, f"{gid}.empty")):
        return gid, "skip"
    cat = retry(stac_client)
    pt = dict(type="Point", coordinates=[lon, lat])
    on = retry(lambda: list(cat.search(collections=["landsat-c2-l2"], intersects=pt, datetime=ON,
                                       query={"platform": {"eq": "landsat-7"}, "eo:cloud_cover": {"lt": 20}},
                                       max_items=200).items()))
    if not on:
        open(os.path.join(RAW, f"{gid}.empty"), "w").write("no slc-on")
        return gid, "no slc-on"
    sel = choose(on, lon, lat)
    if sel is None:
        open(os.path.join(RAW, f"{gid}.empty"), "w").write("no fit")
        return gid, "no fit"
    pr = sel[1]
    on = [it for it in on if (it.properties["landsat:wrs_path"], it.properties["landsat:wrs_row"]) == pr]
    byq = {}
    for it in on:
        byq.setdefault((int(it.properties["datetime"][5:7]) - 1) // 3, []).append(it)
    for q in byq:
        byq[q].sort(key=lambda it: it.properties["eo:cloud_cover"])
    cands = []
    while any(byq.values()):
        for q in sorted(byq):
            if byq[q]:
                cands.append(byq[q].pop(0))
    pool = ThreadPoolExecutor(8)
    refl, val, wat, metas, tries, used_q = [], [], [], [], 0, set()
    for it in cands:
        if len(refl) >= N_DATES or tries >= MAX_TRIES:
            break
        q = (int(it.properties["datetime"][5:7]) - 1) // 3
        if q in used_q and len(set((int(c.properties["datetime"][5:7]) - 1) // 3 for c in cands) - used_q) > 0:
            continue
        tries += 1
        c0, r0, crs, tr, ok = window_for(it, lon, lat)
        if not ok:
            continue
        it = planetary_computer.sign(it)
        try:
            arr, valid, fill, water = read_bands(it, c0, r0, pool)
        except Exception:
            continue
        chip_ok = []
        for k in range(4):
            qi, qj = divmod(k, 2)
            sl = (slice(qi * 256, qi * 256 + 256), slice(qj * 256, qj * 256 + 256))
            chip_ok.append(bool(not fill[sl].any() and (1 - valid[sl].mean()) <= MAX_BAD))
        if not any(chip_ok):
            continue
        refl.append(arr); val.append(valid); wat.append(water); used_q.add(q)
        metas.append(dict(item=it.id, datetime=it.properties["datetime"], pathrow=pr, crs=crs, col0=c0, row0=r0,
                          transform=tr, cloud=it.properties["eo:cloud_cover"], chip_ok=chip_ok,
                          water=[float(water[(k // 2) * 256:(k // 2) * 256 + 256, (k % 2) * 256:(k % 2) * 256 + 256].mean())
                                 for k in range(4)]))
    if not refl:
        pool.shutdown()
        open(os.path.join(RAW, f"{gid}.empty"), "w").write("no clear slc-on")
        return gid, "no clear"
    # SLC-off scene, same path/row
    off_meta, off_arr, off_fill, off_valid = None, None, None, None
    try:
        off = retry(lambda: list(cat.search(collections=["landsat-c2-l2"], intersects=pt, datetime=OFF,
                                            query={"platform": {"eq": "landsat-7"}, "eo:cloud_cover": {"lt": 10},
                                                   "landsat:wrs_path": {"eq": pr[0]}, "landsat:wrs_row": {"eq": pr[1]}},
                                            max_items=50).items()))
        off.sort(key=lambda it: it.properties["eo:cloud_cover"])
        for it in off[:3]:
            c0, r0, crs, tr, ok = window_for(it, lon, lat)
            if not ok:
                continue
            it = planetary_computer.sign(it)
            arr, valid, fill, water = read_bands(it, c0, r0, pool)
            ff = fill.mean()
            if 0.02 < ff < 0.5:  # real SLC gap pattern present, not scene edge
                off_arr, off_fill, off_valid = arr, fill, valid
                off_meta = dict(item=it.id, datetime=it.properties["datetime"], crs=crs, col0=c0, row0=r0,
                                transform=tr, cloud=it.properties["eo:cloud_cover"], fill_frac=float(ff))
                break
    except Exception:
        pass
    pool.shutdown()
    extra = {}
    if off_meta is not None:
        extra = dict(off_refl=off_arr, off_fill=off_fill, off_valid=off_valid)
    tmp = out + ".tmp.npz"
    np.savez(tmp, refl=np.stack(refl), valid=np.stack(val), water=np.stack(wat),
             meta=json.dumps(dict(group_id=gid, lon=lon, lat=lat, dates=metas, slcoff=off_meta)), **extra)
    os.replace(tmp, out)
    return gid, f"ok {len(refl)} off={'y' if off_meta else 'n'}"


def main():
    os.makedirs(RAW, exist_ok=True)
    groups = pd.read_csv(os.path.join(ROOT, "data", "manifest", "groups.csv"))
    nworkers = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    rows = groups.to_dict("records")
    np.random.default_rng(0).shuffle(rows)
    t0 = time.time()
    with ProcessPoolExecutor(nworkers) as ex:
        futs = {ex.submit(process_group, r): r["group_id"] for r in rows}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                gid, msg = f.result()
            except Exception as e:
                gid, msg = futs[f], "ERR " + repr(e)[:200]
            print(f"[{n}/{len(rows)} {time.time() - t0:.0f}s] {gid} {msg}", flush=True)


if __name__ == "__main__":
    main()
