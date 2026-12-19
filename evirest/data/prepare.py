"""Download Sentinel-2 L2A footprints (native 20 m grid) for each spatial group.

Per group: one MGRS tile, a 512x512 window at 20 m, up to N_DATES acquisitions from
different seasons (2022-2024). Bands B2,B3,B4 are read at 10 m and aggregated to 20 m by
an aligned 2x2 area mean; B5,B6,B7,B8A,B11,B12 and SCL are native 20 m.
Stored values are reflectance x 10000 = DN + BOA_ADD_OFFSET (int16), read from metadata.
"""
import os, re, json, time, sys, traceback
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MULTIPLEX", "YES")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.TIF")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", "raw")
BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]
BAND_ID = {"B01": 0, "B02": 1, "B03": 2, "B04": 3, "B05": 4, "B06": 5, "B07": 6, "B08": 7, "B8A": 8,
           "B09": 9, "B10": 10, "B11": 11, "B12": 12}
TEN_M = {"B02", "B03", "B04"}
WIN = 512
N_DATES = 3
MAX_TRIES = 9
DATES = "2022-01-01/2024-12-31"
SCL_BAD = [3, 8, 9, 10, 11]  # shadow, cloud med/high, cirrus, snow
MAX_BAD_FRAC = 0.02


def stac_client():
    import pystac_client, planetary_computer
    return pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                     modifier=planetary_computer.sign_inplace)


def retry(fn, tries=5, wait=3.0):
    for k in range(tries):
        try:
            return fn()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(wait * (k + 1))


def read_window(href, col, row, size):
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(href) as src:
        return src.read(1, window=Window(col, row, size, size), boundless=False)


def parse_offsets(xml_href):
    import requests
    txt = retry(lambda: requests.get(xml_href, timeout=60).text)
    q = float(re.search(r"<BOA_QUANTIFICATION_VALUE[^>]*>([^<]+)<", txt).group(1))
    offs = {int(m.group(1)): float(m.group(2)) for m in
            re.finditer(r'<BOA_ADD_OFFSET band_id="(\d+)">([^<]+)<', txt)}
    base = re.search(r"<PROCESSING_BASELINE>([^<]+)<", txt).group(1)
    return q, offs, base


def chip_qa(scl):
    """Per-quadrant QA on a 512x512 SCL window -> list of 4 dicts (row-major quadrants)."""
    out = []
    for qi in range(2):
        for qj in range(2):
            s = scl[qi * 256:(qi + 1) * 256, qj * 256:(qj + 1) * 256]
            n = s.size
            out.append(dict(nodata=float((s == 0).sum() / n), sat=float((s == 1).sum() / n),
                            bad=float(np.isin(s, SCL_BAD).sum() / n), water=float((s == 6).sum() / n),
                            snow=float((s == 11).sum() / n)))
    return out


def chip_ok(q):
    return q["nodata"] == 0 and q["sat"] == 0 and q["bad"] <= MAX_BAD_FRAC


def choose_tile_and_window(items, lon, lat):
    """Pick the tile where a WINxWIN 20 m window centred at (lon,lat) has most margin."""
    from pyproj import Transformer
    best = None
    by_tile = {}
    for it in items:
        by_tile.setdefault(it.properties["s2:mgrs_tile"], []).append(it)
    for tile, its in by_tile.items():
        it = its[0]
        a = it.assets["B11"]
        tr = a.extra_fields["proj:transform"]
        shp = a.extra_fields["proj:shape"]
        crs = it.properties.get("proj:code") or f"EPSG:{it.properties['proj:epsg']}"
        x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
        col = (x - tr[2]) / tr[0]
        row = (y - tr[5]) / tr[4]
        c0, r0 = int(round(col - WIN / 2)), int(round(row - WIN / 2))
        margin = min(c0, r0, shp[1] - (c0 + WIN), shp[0] - (r0 + WIN))
        if margin >= 0 and (best is None or margin > best[0]):
            best = (margin, tile, c0, r0, crs, tr)
    return best


def dedup(items):
    """One item per (tile, sensing datatake): keep the highest processing baseline."""
    keep = {}
    for it in items:
        key = (it.properties["s2:mgrs_tile"], it.properties["datetime"][:19])
        b = float(it.properties.get("s2:processing_baseline", "0"))
        if key not in keep or b > keep[key][0]:
            keep[key] = (b, it)
    return [v[1] for v in keep.values()]


def order_candidates(items):
    """Round-robin over quarters of the year, lowest scene cloud first within quarter."""
    byq = {}
    for it in items:
        m = int(it.properties["datetime"][5:7])
        byq.setdefault((m - 1) // 3, []).append(it)
    for q in byq:
        byq[q].sort(key=lambda it: it.properties["eo:cloud_cover"])
    out, k = [], 0
    while any(byq.values()):
        for q in sorted(byq):
            if byq[q]:
                out.append(byq[q].pop(0))
    return out


def process_group(row):
    import planetary_computer
    gid, lon, lat = row["group_id"], row["lon"], row["lat"]
    out_npz = os.path.join(RAW, f"{gid}.npz")
    if os.path.exists(out_npz) or os.path.exists(os.path.join(RAW, f"{gid}.empty")):
        return gid, "skip"
    cat = retry(stac_client)
    items = retry(lambda: list(cat.search(collections=["sentinel-2-l2a"], intersects=dict(type="Point", coordinates=[lon, lat]),
                                          datetime=DATES, query={"eo:cloud_cover": {"lt": 20}},
                                          max_items=400).items()))
    if not items:
        open(os.path.join(RAW, f"{gid}.empty"), "w").write("no items")
        return gid, "no items"
    sel = choose_tile_and_window(items, lon, lat)
    if sel is None:
        open(os.path.join(RAW, f"{gid}.empty"), "w").write("no tile fits window")
        return gid, "no tile"
    margin, tile, c0, r0, crs, tr = sel
    items = dedup([it for it in items if it.properties["s2:mgrs_tile"] == tile])
    cands = order_candidates(items)
    refl, scls, metas, used_q = [], [], [], set()
    tries = 0
    pool = ThreadPoolExecutor(10)
    for it in cands:
        if len(refl) >= N_DATES or tries >= MAX_TRIES:
            break
        q = (int(it.properties["datetime"][5:7]) - 1) // 3
        # prefer distinct seasons while candidates from new seasons remain
        if q in used_q and any(((int(c.properties["datetime"][5:7]) - 1) // 3) not in used_q for c in cands[cands.index(it):]):
            continue
        tries += 1
        it = planetary_computer.sign(it)
        try:
            scl = retry(lambda: read_window(it.assets["SCL"].href, c0, r0, WIN))
        except Exception as e:
            continue
        qa = chip_qa(scl)
        ok = [chip_ok(x) for x in qa]
        if not any(ok):
            continue
        try:
            qv, offs, base = parse_offsets(it.assets["product-metadata"].href)
            futs = {}
            for b in BANDS:
                if b in TEN_M:
                    futs[b] = pool.submit(retry, lambda h=it.assets[b].href: read_window(h, 2 * c0, 2 * r0, 2 * WIN))
                else:
                    futs[b] = pool.submit(retry, lambda h=it.assets[b].href: read_window(h, c0, r0, WIN))
            arrs = []
            nod = np.zeros((WIN, WIN), bool)
            for b in BANDS:
                a = futs[b].result().astype(np.float64)
                if b in TEN_M:
                    z = (a == 0).reshape(WIN, 2, WIN, 2).any(axis=(1, 3))
                    a = a.reshape(WIN, 2, WIN, 2).mean(axis=(1, 3))
                else:
                    z = a == 0
                nod |= z
                r = (a + offs.get(BAND_ID[b], 0.0)) * (10000.0 / qv)
                arrs.append(np.clip(np.rint(r), -32768, 32767).astype(np.int16))
        except Exception as e:
            continue
        arr = np.stack(arrs)
        for k in range(4):
            qi, qj = divmod(k, 2)
            if nod[qi * 256:(qi + 1) * 256, qj * 256:(qj + 1) * 256].any():
                ok[k] = False
        if not any(ok):
            continue
        refl.append(arr)
        scls.append(scl.astype(np.uint8))
        used_q.add(q)
        metas.append(dict(item=it.id, datetime=it.properties["datetime"], tile=tile, crs=crs,
                          col0=c0, row0=r0, transform=tr, baseline=base, quant=qv,
                          offsets={b: offs.get(BAND_ID[b], 0.0) for b in BANDS},
                          scene_cloud=it.properties["eo:cloud_cover"], chip_ok=ok, chip_qa=qa,
                          sun_zenith=it.properties.get("s2:mean_solar_zenith")))
    pool.shutdown()
    if not refl:
        open(os.path.join(RAW, f"{gid}.empty"), "w").write(f"no clear date ({tries} tried, {len(cands)} cands)")
        return gid, "no clear"
    tmp = out_npz + ".tmp.npz"
    np.savez(tmp, refl=np.stack(refl), scl=np.stack(scls), meta=json.dumps(dict(group_id=gid, lon=lon, lat=lat,
                                                                                    dates=metas)))
    os.replace(tmp, out_npz)
    return gid, f"ok {len(refl)}"


def main():
    groups = pd.read_csv(os.path.join(ROOT, "data", "manifest", "groups.csv"))
    nworkers = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    order = sys.argv[2] if len(sys.argv) > 2 else "pilot"
    rows = groups.to_dict("records")
    if order == "pilot":  # interleave splits so any prefix is a usable pilot
        rng = np.random.default_rng(0)
        rng.shuffle(rows)
    t0 = time.time()
    n = 0
    with ProcessPoolExecutor(nworkers) as ex:
        futs = {ex.submit(process_group, r): r["group_id"] for r in rows}
        for f in as_completed(futs):
            n += 1
            try:
                gid, msg = f.result()
            except Exception as e:
                gid, msg = futs[f], "ERR " + repr(e)[:200]
            print(f"[{n}/{len(rows)} {time.time() - t0:.0f}s] {gid} {msg}", flush=True)


if __name__ == "__main__":
    main()
