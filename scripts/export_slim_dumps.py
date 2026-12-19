"""Write analysis-ready slim copies of evaluation dumps for archiving.

usage: export_slim_dumps.py OUT_ROOT LISTFILE [WORKERS]

LISTFILE has one "run/tag [full|raw]" per line (tag without "dump_" and ".npz"). Each slim dump keeps the index arrays,
x, xhat, log_dist, ens_std and the scores of the reported heads, saved with np.savez_compressed under the same key
names, so evirest.evaluation.metrics.load_dump reads it unchanged. "raw" also keeps the inputs of the untrained raw
scores (local, ev_var, ev_rm65, ev_rm_fail65, ev_audit_med). "full" keeps every array. Symlinked dumps are recreated
as the same relative symlink. Every kept array is reloaded and compared with the source (np.array_equal).
Writes OUT_ROOT/runs/<run>/dump_<tag>.npz and OUT_ROOT/slim_manifest.jsonl.
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np

SRC = "/root/sate/runs"
HEADS = {"s_const", "s_geom", "s_feat", "s_feat_tta", "s_feat_rm", "s_evid", "s_evid_rm", "s_rm", "s_tta", "s_dis",
         "s_joint", "s_feat_ens", "s_evid_rm_ens"}
FLOATS = {"x", "xhat", "log_dist", "ens_std", "xhat_joint"}
RAW = {"local", "ev_var", "ev_rm65", "ev_rm_fail65", "ev_audit_med"}
DROP_PREFIX = ("s_", "ev_")
DROP = {"guide", "local", "ridge", "lin", "harm", "nir", "ens_mean"}


def keep(k, mode):
    if mode == "full" or k in HEADS or k in FLOATS or (mode == "raw" and k in RAW):
        return True
    return not (k in DROP or k.startswith(DROP_PREFIX))


def one(job):
    rt, mode, out = job
    src = f"{SRC}/{rt.split('/')[0]}/dump_{rt.split('/')[1]}.npz"
    dst = f"{out}/runs/{rt.split('/')[0]}/dump_{rt.split('/')[1]}.npz"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.islink(src):
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.readlink(src), dst)
        return dict(dump=rt, symlink=os.readlink(src))
    if os.path.exists(dst) and os.path.exists(dst + ".ok"):
        return json.load(open(dst + ".ok"))
    t0 = time.time()
    z = np.load(src, allow_pickle=False)
    kept = [k for k in z.files if keep(k, mode)]
    dropped = [k for k in z.files if k not in kept]
    arrs = {k: z[k] for k in kept}
    tmp = dst[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **arrs)
    s = np.load(tmp, allow_pickle=False)
    assert sorted(s.files) == sorted(kept), rt
    for k in kept:
        assert s[k].dtype == arrs[k].dtype and np.array_equal(s[k], arrs[k], equal_nan=arrs[k].dtype.kind == "f"), (rt, k)
    os.replace(tmp, dst)
    rec = dict(dump=rt, mode=mode, src_bytes=os.path.getsize(src), slim_bytes=os.path.getsize(dst), n_entries=int(len(arrs["chip"])) if "chip" in arrs else None,
               kept=kept, dropped=dropped, verified="array_equal", seconds=round(time.time() - t0, 1))
    json.dump(rec, open(dst + ".ok", "w"))
    return rec


def main():
    out, lst = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    jobs = []
    for line in open(lst):
        p = line.split()
        if p and not p[0].startswith("#"):
            jobs.append((p[0], p[1] if len(p) > 1 else "slim", out))
    with Pool(workers) as pool, open(f"{out}/slim_manifest.jsonl", "a") as f:
        for rec in pool.imap_unordered(one, jobs):
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(rec["dump"], rec.get("symlink") or f"{rec['src_bytes']/1e9:.2f} -> {rec['slim_bytes']/1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
