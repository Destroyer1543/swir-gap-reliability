"""Image assets for Fig. 1 (study overview), from stored data only (no inference).

s2   : one Sentinel-2 test chip under the wider-gap (STRESS) mask, from runs/ev3/dump_test_stress.npz: RGB, gap mask, B11
       reference and reconstruction, evid_rm scale, the reference cluster-unit quantile q; plus the same chip's familiar
       (PRIMARY) mask from dump_test_primary.npz. Chip rule, fixed before looking at errors: rep 0, stripes or bursts in both
       SWIR bands, B11 gap fraction 0.15-0.30 of the scored region, highest NDVI variety.
l7   : one Landsat-7 test chip with a real SLC-off pattern (EVIREST_SENSOR=l7): RGB and the gap pattern.
aqua : one Aqua MODIS test chip (EVIREST_SENSOR=modis_aqua): RGB, its dead-detector pattern D and a donor pattern Q
       (pseudo-gap targets are Q and not D).
usage: [EVIREST_SENSOR=...] fig1_assets.py s2|l7|aqua   (writes figures/assets/fig1_<mode>.npz)
"""
import json, os, sys
import numpy as np
from evirest import provenance
provenance.track()

ROOT = "/root/sate"
C0, C1 = 64, 192


def rgb_of(x, idx):
    """True colour with one stretch shared by the three bands (keeps the hue), mild gamma."""
    v = np.asarray(x[idx, C0:C1, C0:C1], np.float64)
    lo, hi = np.percentile(v, 1), np.percentile(v, 99.5)
    return (np.clip((v - lo) / (hi - lo + 1e-9), 0, 1) ** 0.8).transpose(1, 2, 0)


def variety(x, nir, red):
    """Land-cover variety of the scored region: spatial standard deviation of NDVI (selection only, never errors)."""
    n, r = (np.asarray(x[b, C0:C1, C0:C1], np.float64) for b in (nir, red))
    return float(np.nanstd((n - r) / (n + r + 1e-9)))


def chip_maps(d, ci, rep, band=0):
    m = (d["chip"] == ci) & (d["rep"] == rep) & (d["band"] == band)
    out = {}
    for k in ("x", "xhat", "s_evid_rm", "s_feat"):
        a = np.full((128, 128), np.nan)
        a[d["r"][m], d["c"][m]] = d[k][m]
        out[k] = a
    out["T"] = ~np.isnan(out["x"])
    return out


def main():
    mode = sys.argv[1]
    from evirest.data.dataset import ChipStore
    if mode == "s2":
        from evirest.evaluation.metrics import load_dump
        st = ChipStore(["test"])
        d = load_dump(f"{ROOT}/runs/ev3/dump_test_stress.npz")
        m = (d["rep"] == 0) & (d["band"] == 0)
        ch, fam, bs = d["chip"][m], d["family"][m], d["bandset"][m]
        u, first, cnt = np.unique(ch, return_index=True, return_counts=True)
        frac = cnt / 128 ** 2
        ok = u[(fam[first] == 1) & (bs[first] == 2) & (frac >= 0.15) & (frac <= 0.30)]
        contrast = np.array([variety(st.X[i], 6, 2) for i in ok])
        ci = int(ok[np.argmax(contrast)])
        a = chip_maps(d, ci, 0)
        dp = load_dump(f"{ROOT}/runs/ev3/dump_test_primary.npz")
        p = chip_maps(dp, ci, 0)
        cd = json.load(open(f"{ROOT}/runs/ev3/confdetail_test_stress_calcal_primary_cumacro2deg.json"))["heads"]
        b11 = np.asarray(st.X[ci][7, C0:C1, C0:C1], np.float64)
        scale = float(np.nanmedian(a["x"] / b11[a["T"]].mean())) if False else 1.0
        np.savez(f"{ROOT}/figures/assets/fig1_s2.npz", chip=ci, rgb=rgb_of(st.X[ci], [2, 1, 0]), T=a["T"], x=a["x"], xhat=a["xhat"],
                 s_evid_rm=a["s_evid_rm"], s_feat=a["s_feat"], q_evid_rm=cd["evid_rm"]["draws"]["q_px"]["mean"],
                 q_feat=cd["feat"]["draws"]["q_px"]["mean"], T_primary=p["T"], b11_full=b11, family=int(fam[first][u == ci][0]))
        print("s2 chip", ci, "gap frac", a["T"].mean(), "primary frac", p["T"].mean())
    elif mode == "l7":
        st = ChipStore(["test"])
        ok = np.where(st.has_real)[0]
        frac = np.array([np.asarray(st.P[i][C0:C1, C0:C1]).mean() for i in ok])
        cand = ok[(frac >= 0.15) & (frac <= 0.30)]
        contrast = np.array([variety(st.X[i], 3, 2) for i in cand])
        ci = int(cand[np.argmax(contrast)])
        np.savez(f"{ROOT}/figures/assets/fig1_l7.npz", chip=ci, rgb=rgb_of(st.X[ci], [2, 1, 0]), gap=np.asarray(st.P[ci][C0:C1, C0:C1], bool))
        print("l7 chip", ci, "gap frac", np.asarray(st.P[ci][C0:C1, C0:C1]).mean())
    elif mode == "aqua":
        st = ChipStore(["test"])
        ok = np.where(st.has_real)[0]
        frac = np.array([np.asarray(st.P[i][C0:C1, C0:C1]).mean() for i in ok])
        cand = ok[(frac >= 0.3) & (frac <= 0.6)]
        contrast = np.array([variety(st.X[i], 4, 2) for i in cand])
        ci = int(cand[np.argmax(contrast)])
        D = np.asarray(st.P[ci][C0:C1, C0:C1], bool)
        Q = np.asarray(st.P[int(st.pseudo_src[ci][0])][C0:C1, C0:C1], bool)
        np.savez(f"{ROOT}/figures/assets/fig1_aqua.npz", chip=ci, rgb=rgb_of(st.X[ci], [2, 1, 0]), D=D, Q=Q)
        print("aqua chip", ci, "dead frac", D.mean(), "pseudo target frac", (Q & ~D).mean())


if __name__ == "__main__":
    main()
