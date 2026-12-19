"""Dump the joint mean-variance comparator (RESEARCH.md §1.4i) on the same masks as an ev3 dump.

Masks come from the same MaskedChips construction and seeds as scripts/eval_dump.py, and entries are written in the same
(chip, band, row, col) order, so joint_compare.py can assert identity with the ev3 dump of the same tag.
usage: eval_joint.py --name joint_s0 --split test --spec primary --reps 2 --tag test_primary [--family block2d]
       (writes runs/ev3_joint/dump_<tag>.npz with x, xhat, s_joint and the chip table)
"""
import argparse, json, os, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from evirest.data.dataset import ChipStore, MaskedChips, get_stats, fetch_x
from evirest.data import gaps
from evirest.models.reconstructor import build_masks
from evirest.config import SWIR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from train_joint import load_joint  # noqa: E402
SEED_BASE = dict(dev=20_000_000, cal=30_000_000, test=40_000_000, geo=50_000_000, uncfit=60_000_000)  # = eval_dump.py
R0, R1 = 64, 192


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--spec", default="primary")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--family", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="ev3_joint")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    out = os.path.join(ROOT, "runs", a.out)
    os.makedirs(out, exist_ok=True)
    dev = torch.device("cuda")
    model = load_joint(a.name, dev)
    store = ChipStore([a.split])
    mk = {k: v for k, v in dict(family=a.family).items() if v is not None}
    ds = MaskedChips(store, gaps.SPECS[a.spec], seed_base=SEED_BASE[a.split], reps=a.reps, with_geom=True, mask_kw=mk)
    dl = DataLoader(ds, batch_size=32, num_workers=a.workers)
    rec = {k: [] for k in ("chip", "rep", "band", "r", "c", "x", "xhat", "s_joint")}
    t0 = time.time()
    for bi, b in enumerate(dl):
        x, v, d = fetch_x(b, store, dev), b["v"].to(dev), b["d"].to(dev)
        M, T = build_masks(v, d, b["vb"].to(dev) if "vb" in b else None)
        if "dguide" in b:  # all-band gaps: guidance hidden too (as evirest.pipeline.frozen_step)
            M[:, :M.shape[1] - 2] &= b["dguide"].to(dev)[:, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xhat, _, sigma = model(x, M)
        T = T[:, :, R0:R1, R0:R1]
        i_, b_, r_, c_ = T.nonzero(as_tuple=True)
        xs = x[:, SWIR, R0:R1, R0:R1].float()
        rec["chip"].append(b["idx"].numpy()[i_.cpu().numpy()])
        rec["rep"].append(b["rep"].numpy()[i_.cpu().numpy()].astype(np.int8))
        rec["band"].append(b_.cpu().numpy().astype(np.int8))
        rec["r"].append(r_.cpu().numpy().astype(np.uint8))
        rec["c"].append(c_.cpu().numpy().astype(np.uint8))
        rec["x"].append(xs[i_, b_, r_, c_].cpu().numpy())
        rec["xhat"].append(xhat.float()[:, :, R0:R1, R0:R1][i_, b_, r_, c_].cpu().numpy())
        rec["s_joint"].append(sigma.float()[:, :, R0:R1, R0:R1][i_, b_, r_, c_].cpu().numpy())
        if bi % 20 == 0:
            print(f"batch {bi}/{len(dl)} {time.time() - t0:.0f}s", flush=True)
    res = {k: np.concatenate(v) for k, v in rec.items()}
    from evirest.provenance import record
    ver = record(out, a.tag, __file__, vars(a), [os.path.join(ROOT, "runs", a.name, "best.pt")])
    meta = dict(args=vars(a), chips=store.df.to_dict("list"), code_version=ver)
    np.savez(os.path.join(out, f"dump_{a.tag}.npz"), meta=json.dumps(meta), **res)
    print("wrote", a.tag, len(res["x"]), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
