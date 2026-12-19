"""Re-dump determinism: compare predictions and scales of a re-dumped condition with the canonical dump.

Entries are matched on (chip, rep, band, r, c); masks are seeded identically, so the hidden-entry sets should match
exactly. Reports the matched count, unmatched counts and max |difference| of xhat and every shared s_<head>; asserts unique
keys, identical reference values and finite values, and fails on unmatched entries.
usage: determinism_check.py RUN_A RUN_B TAG [TAG ...]   (writes runs/RUN_B/determinism.json)
"""
import json, sys
import numpy as np
from evirest.evaluation.metrics import load_dump
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = "/root/sate"


def key(d):
    return (((d["chip"].astype(np.int64) * 16 + d["rep"]) * 2 + d["band"]) * 256 + d["r"]) * 256 + d["c"]


def main():
    ra, rb, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
    out = dict(run_a=ra, run_b=rb, tags=tags, n_matched=0, n_only_a=0, n_only_b=0, max_abs_xhat=0.0, max_abs_scale={})
    for t in tags:
        A = load_dump(f"{ROOT}/runs/{ra}/dump_{t}.npz")
        B = load_dump(f"{ROOT}/runs/{rb}/dump_{t}.npz")
        ka, kb = key(A), key(B)
        assert len(np.unique(ka)) == len(ka) and len(np.unique(kb)) == len(kb), f"{t}: duplicate entry keys"
        common, ia, ib = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
        out["n_matched"] += int(len(common))
        out["n_only_a"] += int(len(ka) - len(common))
        out["n_only_b"] += int(len(kb) - len(common))
        assert np.array_equal(A["x"][ia], B["x"][ib]), f"{t}: reference values differ (different chips?)"
        sa = {k for k in A if k.startswith("s_")} & {k for k in B if k.startswith("s_")}
        out.setdefault("heads_compared", {})[t] = sorted(k[2:] for k in sa)
        for k in ["xhat"] + sorted(sa):
            va, vb = A[k][ia].astype(np.float64), B[k][ib].astype(np.float64)
            assert np.isfinite(va).all() and np.isfinite(vb).all(), f"{t}: non-finite {k}"
            v = float(np.abs(va - vb).max())
            if k == "xhat":
                out["max_abs_xhat"] = max(out["max_abs_xhat"], v)
            else:
                out["max_abs_scale"][k[2:]] = max(out["max_abs_scale"].get(k[2:], 0.0), v)
        print(t, len(common), out["max_abs_xhat"], out["max_abs_scale"], flush=True)
    out["identical"] = out["n_only_a"] == 0 and out["n_only_b"] == 0 and out["max_abs_xhat"] == 0 and \
        all(v == 0 for v in out["max_abs_scale"].values())
    json.dump(out, open(f"{ROOT}/runs/{rb}/determinism.json", "w"), indent=1)
    if out["n_only_a"] or out["n_only_b"]:
        raise SystemExit(f"unmatched entries: {out['n_only_a']} only in {ra}, {out['n_only_b']} only in {rb}")


if __name__ == "__main__":
    main()
