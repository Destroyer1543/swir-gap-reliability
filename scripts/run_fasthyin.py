"""FastHyIn / WCLF (--method) on a preregistered subset (chip index % every == 0, all reps), CPU-parallel.

Masks are identical to eval_dump (same seed formula), so entries join on (chip, rep, band, r, c).
"""
import argparse, os, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

from evirest.data.dataset import ChipStore
from evirest.data import gaps
from evirest.baselines.classical import fasthyin, wclf, halrtc
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED_BASE = dict(dev=20_000_000, cal=30_000_000, test=40_000_000, geo=50_000_000)
SPECS = dict(primary=gaps.PRIMARY, stress=gaps.STRESS)
_S = None


def _init(split):
    global _S
    _S = ChipStore([split], mmap=True)


def work(args):
    ci, rep, seed, spec, method = args
    x = np.array(_S.X[ci], np.float64)
    v = np.array(_S.V[ci])
    d, info = gaps.sample_mask(seed, SPECS[spec])
    av = np.repeat(v[None], 9, 0)
    av[7:9] &= d
    T = (v[None] & ~d)[:, 64:192, 64:192]
    if method in ("wclf", "halrtc"):
        torch.set_num_threads(1)
        fn = wclf if method == "wclf" else halrtc
        est = fn(torch.from_numpy(x).float(), torch.from_numpy(av)).double().numpy()
        k = -1
    else:
        est, k = fasthyin(x, av)
    b, r, c = np.nonzero(T)
    return ci, rep, b, r, c, est[7:9, 64:192, 64:192][T].astype(np.float32), k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--spec", default="primary")
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default="fasthyin")
    a = ap.parse_args()
    st = ChipStore([a.split], mmap=True)
    jobs = [(ci, rep, SEED_BASE[a.split] + 1000 * ci + rep, a.spec, a.method)
            for ci in range(0, len(st), a.every) for rep in range(a.reps)]
    del st
    print("jobs", len(jobs), flush=True)
    res = []
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.split,)) as ex:
        for i, r in enumerate(ex.map(work, jobs, chunksize=2)):
            res.append(r)
            if i % 100 == 0:
                print(i, f"{time.time() - t0:.0f}s", flush=True)
    out = os.path.join(ROOT, "runs", a.out)
    os.makedirs(out, exist_ok=True)
    cat = lambda j: np.concatenate([np.full(len(r[2]), r[j]) if j < 2 else r[j] for r in res])
    np.savez(os.path.join(out, f"{a.method}_{a.split}_{a.spec}.npz"), chip=cat(0), rep=cat(1), band=cat(2),
             r=cat(3), c=cat(4), pred=cat(5), k=np.array([r[6] for r in res]))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
