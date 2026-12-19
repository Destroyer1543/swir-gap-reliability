"""Export reconstructed SWIR products with provenance, calibrated intervals and acceptance (plan Sec. 12).

GeoTIFF per chip (central 128x128 scoring region, native 20 m grid, CRS/transform of the source tile):
  1-2  B11, B12 (reflectance): observed values copied exactly; hidden values reconstructed
  3-6  B11_lo, B11_hi, B12_lo, B12_hi: pixel-90 split-conformal interval (q from the cal report) for
       reconstructed & supported entries; NaN elsewhere (observed: no gap-reconstruction interval;
       unsupported: abstain)
  7-8  source_B11, source_B12: 0 observed, 1 reconstructed, 2 unavailable (invalid in product)
  9-10 accepted_B11, accepted_B12: 1 if reconstructed, supported (F1) and scale <= tau (cal quantile
       giving 80% retention), else 0; observed pixels 1
Tags: interval_kind=pixel_90_split_conformal, calibration report, head, point model, mask seed.
"""
import argparse, json, os
import numpy as np
import torch
import rasterio
from rasterio.transform import Affine

from evirest.data.dataset import ChipStore, MaskedChips, get_stats, RAW
from evirest.data import gaps
from evirest.pipeline import load_point, frozen_step
from evirest.models.scale import ScaleHead, assemble, parse_variant, VARIANTS
from evirest.evidence.local import FEATURE_NAMES
from evirest.evaluation.metrics import load_dump
from evirest.config import SWIR, SENSOR, BANDS

MODIS_SIN = "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs"
MODIS_PIX, MODIS_X0, MODIS_Y0 = 463.312716525, -20015109.354, 10007554.677

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--point", default="plong_s0")
    ap.add_argument("--heads", default="fh_main")
    ap.add_argument("--head", default="evid_rm")
    ap.add_argument("--report", default="runs/ev_main/report_test_primary.json")
    ap.add_argument("--cal_dump", default="runs/ev_main/dump_cal_primary.npz")
    ap.add_argument("--split", default="test")
    ap.add_argument("--chips", default="0,1,2,3")
    ap.add_argument("--spec", default="primary")
    ap.add_argument("--family", default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", default="runs/products")
    ap.add_argument("--real_mask", default=None, help="MODIS genuine product: swir1 (real Aqua b6 dead detectors)")
    ap.add_argument("--tau_q", type=float, default=0.8)
    ap.add_argument("--note", default="", help="free-text validity note written as a GeoTIFF tag (e.g. calibration population)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    mean_np, std_np = get_stats()
    mean, std = torch.tensor(mean_np, device=dev), torch.tensor(std_np, device=dev)
    model = load_point(a.point, dev)
    ck = torch.load(os.path.join(ROOT, "runs", a.heads, f"head_{a.head}.pt"), map_location="cpu", weights_only=False)
    head = ScaleHead(ck["cin"], 0.005 * std_np[SWIR], **ck.get("arch", {})); head.load_state_dict(ck["state"]); head = head.to(dev).eval()
    q = json.load(open(os.path.join(ROOT, a.report)))["conformal"][a.head]["pixel_90"]["q"]
    cal = load_dump(os.path.join(ROOT, a.cal_dump))
    tau = float(np.quantile(cal[f"s_{a.head}"], a.tau_q))
    st = ChipStore([a.split])
    idx = np.array([int(c) for c in a.chips.split(",")])
    mk = {k: v for k, v in dict(family=a.family, width=a.width).items() if v is not None}
    ds = MaskedChips(st, gaps.SPECS[a.spec], seed_base=0, with_geom=True, index=idx, fixed_seed=a.seed, mask_kw=mk,
                     real_mask=a.real_mask)
    b = torch.utils.data.default_collate([ds[i] for i in range(len(idx))])
    bv, sp = parse_variant(a.head)
    o = frozen_step(b, st, [model], mean, std, dev, rank=5, need_evid=True, need_remask=VARIANTS[bv][4])
    s = head(assemble(bv, o["h"], o["geom"], o["evid"], None, o.get("remask"), o.get("tex")))
    fail = o["evid"][:, :, FEATURE_NAMES.index("fail")] > 0
    os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
    for k, ci in enumerate(idx):
        row = st.df.iloc[ci]
        if SENSOR.startswith("modis"):
            zm = np.load(os.path.join(RAW, row.file))
            mm = json.loads(str(zm["meta"]))
            x0 = MODIS_X0 + (mm["h"] * 2400 + mm["col0"] + 64) * MODIS_PIX
            y0 = MODIS_Y0 - (mm["v"] * 2400 + mm["row0"] + 64) * MODIS_PIX
            transform = Affine(MODIS_PIX, 0, x0, 0, -MODIS_PIX, y0)
            meta = dict(crs=MODIS_SIN, item=f"{mm['aqua']} (reference: {mm['terra']})")
        else:
            meta = json.loads(str(np.load(os.path.join(RAW, f"{row.group_id}.npz"))["meta"]))["dates"][int(row.date_idx)]
            tr = meta["transform"]
            qi, qj = divmod(int(row.quad), 2)
            c0, r0 = meta["col0"] + qj * 256 + 64, meta["row0"] + qi * 256 + 64
            transform = Affine(tr[0], tr[1], tr[2] + c0 * tr[0], tr[3], tr[4], tr[5] + r0 * tr[4])
        v = b["v"][k, 64:192, 64:192].numpy()
        Tm = o["T"][k].cpu().numpy()
        xh = o["xhat"][k].cpu().numpy()
        sc = s[k].cpu().numpy()
        sup = ~fail[k].cpu().numpy()
        lo = np.where(Tm & sup, xh - q * sc, np.nan)
        hi = np.where(Tm & sup, xh + q * sc, np.nan)
        source = np.where(~v[None], 2, np.where(Tm, 1, 0)).astype(np.float32)
        accepted = np.where(Tm, (sup & (sc <= tau)), source == 0).astype(np.float32)
        bands = [xh[0], xh[1], lo[0], hi[0], lo[1], hi[1], source[0], source[1], accepted[0], accepted[1]]
        s1, s2 = BANDS[SWIR[0]], BANDS[SWIR[1]]
        names = [s1, s2, f"{s1}_lo90", f"{s1}_hi90", f"{s2}_lo90", f"{s2}_hi90", f"source_{s1}", f"source_{s2}",
                 f"accepted_{s1}", f"accepted_{s2}"]
        if SENSOR == "modis_aquax":  # independent reference for validation only (Terra b6, same 8-day period)
            bands.append(np.where(Tm[0], o["x"][k, 0].cpu().numpy(), np.nan))
            names.append("reference_terra_b06_at_reconstructed")
        fn = os.path.join(ROOT, a.out, f"{SENSOR}_{a.split}_chip{ci}.tif")
        with rasterio.open(fn, "w", driver="GTiff", height=128, width=128, count=len(bands), dtype="float32",
                           crs=meta["crs"], transform=transform, compress="deflate", nodata=np.nan) as dst:
            for j, (arr, nm) in enumerate(zip(bands, names), 1):
                dst.write(np.where(v, arr, np.nan).astype(np.float32) if (j <= 6 or j > 10) else arr.astype(np.float32), j)
                dst.set_band_description(j, nm)
            dst.update_tags(interval_kind="pixel_90_split_conformal", q=str(q), head=a.head, point_model=a.point,
                            acceptance_tau=str(tau), acceptance_rule="supported (F1) and scale <= 80% cal quantile",
                            source_codes="0 observed, 1 reconstructed, 2 unavailable", mask_seed=str(a.seed),
                            calibration_report=a.report, product=meta["item"], **({"validity_note": a.note} if a.note else {}))
        n_rec = int(Tm.sum())
        print(f"{fn}: reconstructed {n_rec}, supported {int((Tm & sup).sum())}, accepted {int(accepted[Tm].sum())}")


if __name__ == "__main__":
    main()
