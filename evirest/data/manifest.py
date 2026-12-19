"""Spatial groups and grouped geographic splits.

A spatial group is a 10.24 km x 10.24 km footprint (512x512 pixels on the native 20 m
Sentinel-2 grid). Group centres are sampled area-proportionally over land and kept at
least MIN_SEP_KM apart, so footprints of different groups are separated by > 25 km.
Splits are assigned at the level of 2-degree macro-cells; the geographic-challenge
split (all of South America) is preregistered and never used for fitting or tuning.
"""
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AUX = os.path.join(ROOT, "data", "aux")
MIN_SEP_KM = 40.0
LAT_RANGE = (-56.0, 65.0)
MACRO_DEG = 2.0
CHALLENGE_CONTINENT = "South America"
SPLIT_P = {"fit": 0.45, "uncfit": 0.12, "dev": 0.10, "cal": 0.15, "test": 0.18}
SPLITS = ["fit", "uncfit", "dev", "cal", "test", "geo"]


def haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def sample_groups(n, seed=0):
    rng = np.random.default_rng(seed)
    land = gpd.read_file(f"zip://{AUX}/ne_50m_land.zip")
    countries = gpd.read_file(f"zip://{AUX}/ne_50m_admin0.zip")[["NAME", "CONTINENT", "SUBREGION", "geometry"]]
    countries = countries[~countries.CONTINENT.isin(["Antarctica", "Seven seas (open ocean)"])]
    countries = countries[countries.NAME != "Greenland"]
    land_u = land.union_all()
    lo, hi = np.sin(np.radians(LAT_RANGE[0])), np.sin(np.radians(LAT_RANGE[1]))
    acc = []
    while len(acc) < n:
        m = 20000
        lon = rng.uniform(-180, 180, m)
        lat = np.degrees(np.arcsin(rng.uniform(lo, hi, m)))  # uniform on sphere
        pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
        inland = pts.within(land_u).values
        for x, y in zip(lon[inland], lat[inland]):
            if acc:
                a = np.asarray(acc)
                if haversine_km(a[:, 0], a[:, 1], x, y).min() < MIN_SEP_KM:
                    continue
            acc.append((x, y))
            if len(acc) >= n:
                break
    df = pd.DataFrame(acc, columns=["lon", "lat"])
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs="EPSG:4326")
    g = gpd.sjoin(g, countries, how="left", predicate="within").drop(columns=["index_right"])
    g = g[~g.index.duplicated()]
    g = g.dropna(subset=["CONTINENT"]).reset_index(drop=True)  # drops Greenland/islands not in admin0
    g["group_id"] = [f"g{i:05d}" for i in range(len(g))]
    g["macro"] = [f"{int(np.floor(x / MACRO_DEG))}_{int(np.floor(y / MACRO_DEG))}" for x, y in zip(g.lon, g.lat)]
    # split assignment by macro-cell
    macros = sorted(set(g.macro[g.CONTINENT != CHALLENGE_CONTINENT]))
    rng2 = np.random.default_rng(seed + 1)
    names, probs = list(SPLIT_P), np.array(list(SPLIT_P.values()))
    assign = dict(zip(macros, rng2.choice(names, size=len(macros), p=probs / probs.sum())))
    g["split"] = [("geo" if c == CHALLENGE_CONTINENT else assign[m]) for c, m in zip(g.CONTINENT, g.macro)]
    return pd.DataFrame(g.drop(columns="geometry"))


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2600
    df = sample_groups(n)
    out = os.path.join(ROOT, "data", "manifest", "groups.csv")
    df.to_csv(out, index=False)
    print(df.split.value_counts())
    print(df.CONTINENT.value_counts())
