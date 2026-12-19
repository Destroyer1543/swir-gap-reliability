"""Split map of the Sentinel-2 groups (fit, uncertainty-fit, dev, calibration, test, South-America geographic challenge) and the
MODIS tiles, on Natural Earth 1:50m land. Colours: splits are a nominal variable; the palette is the paper's validated set.
usage: fig_splitmap.py   (writes figures/fig_splitmap_final.{pdf,png})
"""
import os
import geopandas as gpd
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
from evirest import provenance
provenance.track()

ROOT = "/root/sate"
INK, INK2 = "#0b0b0b", "#52514e"
COL = {"fit": "#c9c8c3", "uncfit": "#8c564b", "dev": "#17becf", "cal": "#1f3a93", "test": "#0b0b0b", "geo": "#c2185b"}  # not the method palette
LAB = {"fit": "fit, reconstructor", "uncfit": "uncertainty-fit, heads", "dev": "dev, selection", "cal": "calibration",
       "test": "test", "geo": "South America, geographic challenge"}


def main():
    land = gpd.read_file(f"zip://{ROOT}/data/aux/ne_50m_land.zip")
    g = pd.read_csv(f"{ROOT}/data/manifest/groups.csv")
    from evirest.data.dataset import ChipStore
    used = {k: set(ChipStore([k]).df.group_id.unique()) for k in ("fit", "uncfit", "dev", "cal", "test", "geo")}  # groups in the stores
    g = g[[gid in used[sp] for gid, sp in zip(g.group_id, g.split)]]
    fig, ax = plt.subplots(figsize=(7.16, 3.6))
    land.plot(ax=ax, color="#f1f0ec", edgecolor="#d9d8d3", linewidth=0.3)
    for k in ("fit", "uncfit", "dev", "cal", "test", "geo"):
        d = g[g.split == k]
        ax.scatter(d.lon, d.lat, s=4, color=COL[k], label=f"{LAB[k]}, n = {len(d)}", linewidths=0, zorder=3)
    mp = f"{ROOT}/data/manifest/chips_modis.csv"
    if os.path.exists(mp):
        m = pd.read_csv(mp)
        if {"lon", "lat"} <= set(m.columns):
            t = m.groupby("tile")[["lon", "lat"]].mean()
            ax.scatter(t.lon, t.lat, s=18, facecolor="none", edgecolor="#2e7d32", linewidths=0.8, label=f"MODIS tiles, n = {len(t)}", zorder=4)
    ax.set_xlim(-180, 180); ax.set_ylim(-60, 75)
    ax.set_xticks(range(-180, 181, 60)); ax.set_yticks(range(-60, 76, 30))
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ax.spines.values():
        s.set_color("#d9d8d3")
    ax.set_xlabel("Longitude (°)", fontsize=8, color=INK2); ax.set_ylabel("Latitude (°)", fontsize=8, color=INK2)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", fontsize=8, frameon=False, markerscale=2.4, ncol=3, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.2, 1, 1.02))
    for ext in ("pdf", "png"):
        fig.savefig(f"{ROOT}/figures/fig_splitmap_final.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.02)
    print("wrote splitmap", g.split.value_counts().to_dict())


if __name__ == "__main__":
    main()
