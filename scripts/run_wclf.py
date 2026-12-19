"""Published comparator: within-class local fitting (Shen et al., JSTARS 2011; our port evirest.baselines.classical.wclf with
default parameters) on the masks of an evaluation dump (RESEARCH.md §1.4j J8). CPU-parallel; entries joined to the dump.
Reports MAE (equal band weight) of WCLF, the dump's reconstructor and local PCA on identical entries, and paired bootstrap
differences over tiles (MODIS) or groups (S2).
usage: run_wclf.py RUN TAG --split test --spec primary --reps 2 [--every 6] [--family F --width W] [--real_mask pseudo]
       (writes runs/RUN/wclf_<tag>.json)
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate
from evirest.data.dataset import ChipStore, MaskedChips, fetch_x
from evirest.data import gaps
from evirest.models.reconstructor import build_masks
from evirest.baselines.classical import wclf
from evirest.config import SWIR
from evirest.evaluation.metrics import load_dump, spatial_clusters
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json

ROOT = "/root/sate"
R0, R1 = 64, 192
SEED_BASE = dict(dev=20_000_000, cal=30_000_000, test=40_000_000, geo=50_000_000)
_S, _D = None, None


def _init(a):
    global _S, _D
    torch.set_num_threads(1)
    _S = ChipStore([a["split"]])
    mk = {k: v for k, v in dict(family=a["family"], width=a["width"]).items() if v is not None}
    index = np.arange(0, len(_S), a["every"])
    _D = MaskedChips(_S, gaps.SPECS[a["spec"]], seed_base=SEED_BASE[a["split"]], reps=a["reps"], with_geom=False, mask_kw=mk,
                     real_mask=a["real_mask"], index=index)


def work(i):
    b = default_collate([_D[i]])
    x, v, d = fetch_x(b, _S, "cpu"), b["v"], b["d"]
    M, T = build_masks(v, d, b["vb"] if "vb" in b else None)
    if "dguide" in b:
        M[:, :M.shape[1] - 2] &= b["dguide"][:, None]
    est = wclf(x[0].float(), M[0])
    T = T[0, :, R0:R1, R0:R1]
    b_, r_, c_ = T.nonzero(as_tuple=True)
    p = est[SWIR][:, R0:R1, R0:R1][b_, r_, c_].numpy()
    return int(b["idx"][0]), int(b["rep"][0]), b_.numpy().astype(np.int8), r_.numpy().astype(np.uint8), c_.numpy().astype(np.uint8), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("tag")
    ap.add_argument("--split", default="test")
    ap.add_argument("--spec", default="primary")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--family", default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--real_mask", default=None)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--max_items", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    n = len(ChipStore([a.split])) // 1
    nit = len(range(0, n, a.every)) * a.reps
    if a.max_items:
        nit = min(nit, a.max_items)
    res = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(vars(a),)) as ex:
        for i, r in enumerate(ex.map(work, range(nit), chunksize=2)):
            res.append(r)
            if i % 100 == 0:
                print(i, nit, f"{time.time() - t0:.0f}s", flush=True)
    chip = np.concatenate([np.full(len(r[2]), r[0], np.int64) for r in res])
    rep = np.concatenate([np.full(len(r[2]), r[1], np.int64) for r in res])
    band, rr, cc, pred = (np.concatenate([r[j] for r in res]) for j in (2, 3, 4, 5))
    D = load_dump(f"{ROOT}/runs/{a.run}/dump_{a.tag}.npz")
    key = lambda ch, re, ba, ro, co: ((ch.astype(np.int64) * 16 + re) * 2 + ba) * 65536 + ro.astype(np.int64) * 256 + co
    kd, kw = key(D["chip"], D["rep"], D["band"], D["r"], D["c"]), key(chip, rep, band, rr, cc)
    o = np.argsort(kd, kind="stable")
    pos = np.searchsorted(kd[o], kw)
    assert (pos < len(kd)).all() and (kd[o][pos] == kw).all(), "WCLF entries not found in the dump"
    j = o[pos]
    x = D["x"][j].astype(np.float64)
    er = dict(wclf=np.abs(pred - x), reconstructor=np.abs(D["xhat"][j] - x), local=np.abs(D["local"][j] - x), ridge=np.abs(D["ridge"][j] - x))
    lab, cname = spatial_clusters(D)
    unit = lab[D["group"][j]] if cname == "tile" else D["group"][j]
    uu, ui = np.unique(unit, return_inverse=True)
    bands = sorted(set(band.tolist()))
    S = {m: np.stack([np.bincount(ui[band == b], weights=e[band == b], minlength=len(uu)) for b in bands]) for m, e in er.items()}
    N = np.stack([np.bincount(ui[band == b], minlength=len(uu)).astype(float) for b in bands])
    mae = lambda m, w: float(np.mean((S[m] @ w) / (N @ w)))
    w0 = np.ones(len(uu))
    rng = np.random.default_rng(11)
    W = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu)).astype(float) for _ in range(2000)]
    out = dict(run=a.run, tag=a.tag, args=vars(a), n_entries=int(len(pred)), n_dump_entries=int(len(kd)), n_units=int(len(uu)),
               unit="tile" if cname == "tile" else "group", mae={m: mae(m, w0) for m in er}, paired={})
    for m in ("reconstructor", "local", "ridge"):
        bs = [mae("wclf", w) - mae(m, w) for w in W]
        out["paired"][f"wclf_minus_{m}"] = dict(est=out["mae"]["wclf"] - out["mae"][m], lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    print(json.dumps({k: out[k] for k in ("n_entries", "n_dump_entries", "n_units", "mae", "paired")}, indent=1), f"{time.time() - t0:.0f}s")
    json.dump(out, open(f"{ROOT}/runs/{a.run}/wclf_{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
