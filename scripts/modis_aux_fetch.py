"""Auxiliary MODIS layers for defect provenance and geometry stratification (review round 2).

For every stored chip of the given splits, read the same 256x256 window of the Aqua (and Terra) items:
sur_refl_qc_500m (per-band 4-bit quality: band n at bits 2+4(n-1), i.e. band 6 = bits 22-25), sur_refl_vzen
(view zenith, 0.01 deg), sur_refl_day_of_year (compositing day). Saved to data/raw_modis_aux/<chip file>.

usage: python3 scripts/modis_aux_fetch.py [--splits cal,test,geo] [--workers 16]
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

from evirest.data.prepare import stac_client, retry, read_window, ROOT

RAW = os.path.join(ROOT, "data", "raw_modis")
AUX = os.path.join(ROOT, "data", "raw_modis_aux")
LAYERS = ("sur_refl_qc_500m", "sur_refl_vzen", "sur_refl_day_of_year")


def main():
    import planetary_computer
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="cal,test,geo")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(AUX, exist_ok=True)
    df = pd.read_csv(os.path.join(ROOT, "data", "manifest", "chips_modis.csv"))
    df = df[df.split.isin(a.splits.split(",")) & df.primary]
    col = retry(stac_client).get_collection("modis-09A1-061")
    cache = {}

    def item(iid):
        if iid not in cache:
            cache[iid] = planetary_computer.sign(retry(lambda: col.get_item(iid)))
        return cache[iid]

    def work(f):
        out = os.path.join(AUX, f)
        if os.path.exists(out):
            return "skip"
        m = json.loads(str(np.load(os.path.join(RAW, f))["meta"]))
        r0, c0 = m["row0"], m["col0"]
        res = {}
        for plat in ("aqua", "terra"):
            it = item(m[plat])
            for lay in LAYERS:
                if plat == "terra" and lay == "sur_refl_qc_500m":
                    continue
                res[f"{plat}_{lay.replace('sur_refl_', '')}"] = retry(lambda h=it.assets[lay].href: read_window(h, c0, r0, 256))
        np.savez_compressed(out + ".tmp.npz", **res)
        os.replace(out + ".tmp.npz", out)
        return "ok"

    files = df.file.tolist()
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(work, f): f for f in files}
        for n, fu in enumerate(as_completed(futs), 1):
            try:
                msg = fu.result()
            except Exception as e:
                msg = "ERR " + repr(e)[:120]
            if n % 100 == 0 or msg.startswith("ERR"):
                print(f"[{n}/{len(files)} {time.time() - t0:.0f}s] {futs[fu]} {msg}", flush=True)
    print("done", len(files))


if __name__ == "__main__":
    main()
