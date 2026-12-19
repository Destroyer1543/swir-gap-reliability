"""H1-shift: difference-in-differences of the (ref - main) reliability gap between two dumps
(e.g. geo vs test, stress vs primary). Group bootstraps are independent across the two dumps
(disjoint groups for geo vs test: different seeds; for stress vs primary on the same split the groups coincide and
the same resampling weights are used, i.e. a paired bootstrap).
usage: did.py --run ev_main --a test_primary --b geo_primary --main evid_rm --ref feat"""
import argparse, json, os
import numpy as np
import pandas as pd
from evirest.evaluation.metrics import load_dump, boot_stats, binned_presort, binned_curve, aurc, RET, spatial_clusters
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
ap.add_argument("--main", default="evid_rm")
ap.add_argument("--ref", default="feat")
ap.add_argument("--nboot", type=int, default=1000)
a = ap.parse_args()
res = {}
gorder = {}
seeds = {a.a: 1, a.b: 2}  # group bootstrap seeds; re-set to the same seed below when the two dumps share groups
clus = {}  # spatial-cluster bootstrap (S2 2-degree macro-cell / MODIS tile), binned curves
I80 = int(np.argmin(np.abs(RET - 0.8)))
dumps = {tag: load_dump(os.path.join(ROOT, "runs", a.run, f"dump_{tag}.npz")) for tag in (a.a, a.b)}
for tag, d in dumps.items():
    gorder[tag] = np.asarray(d["_groups"])[np.unique(d["group"])]
if len(np.intersect1d(gorder[a.a], gorder[a.b])):
    seeds[a.b] = seeds[a.a]  # same groups: identical resampling weights = paired bootstrap (order asserted below)
for tag in (a.a, a.b):
    d = dumps.pop(tag)
    lab, cname = spatial_clusters(d)
    G = len(d["_groups"])
    errf = np.abs(d["xhat"] - d["x"]).astype(np.float64)
    pre = {k: binned_presort(d, d[f"s_{k}"], d["group"], G, {"err": errf}) for k in (a.main, a.ref)}
    clus[tag] = dict(lab=lab, cname=cname, pre=pre)
    d["err"] = np.abs(d["xhat"] - d["x"])
    bs = boot_stats(d, {k: d[f"s_{k}"] for k in (a.main, a.ref)}, a.nboot, seed=seeds[tag])
    gap = bs[a.ref] - bs[a.main]  # >0: main better; cols: AURC, MAE@80
    rel = gap[:, 1] / bs[a.ref][:, 1]
    res[tag] = dict(daurc=gap[:, 0], rel80=rel, groups=int(len(np.unique(d["group"]))))
# pairing check: the shared seed pairs bootstrap draws only if both dumps index the same groups in the same order
ga, gb = gorder[a.a], gorder[a.b]
overlap = len(np.intersect1d(ga, gb))
if overlap:
    assert overlap == len(ga) == len(gb) and (ga == gb).all(), "groups overlap but group order differs: pairing invalid"
out = {"pairing": "paired (identical group order verified)" if overlap else "independent (disjoint groups)"}
for k in ("daurc", "rel80"):
    A, B = res[a.a][k], res[a.b][k]
    did = B - A  # same bootstrap index => paired when groups coincide; independent otherwise
    out[k] = dict(a=float(A[0]), a_ci=[float(np.percentile(A[1:], 2.5)), float(np.percentile(A[1:], 97.5))],
                  b=float(B[0]), b_ci=[float(np.percentile(B[1:], 2.5)), float(np.percentile(B[1:], 97.5))],
                  did=float(did[0]), did_ci=[float(np.percentile(did[1:], 2.5)), float(np.percentile(did[1:], 97.5))],
                  p_did_le0=float(np.mean(did[1:] <= 0)), did_se=float(did[1:].std(ddof=1)))
# cluster-level bootstrap of the DiD (shared cluster draws when the two dumps share their clusters)
la, lb = clus[a.a]["lab"], clus[a.b]["lab"]
same = len(la) == len(lb) and (la == lb).all() and bool(overlap)
rng_a, rng_b = np.random.default_rng(31), np.random.default_rng(32)


def gaps(c, w):
    cm, cr = binned_curve(c["pre"][a.main], w, "err"), binned_curve(c["pre"][a.ref], w, "err")
    return aurc(cr) - aurc(cm), (cr[I80] - cm[I80]) / cr[I80]


ka, kb = la.max() + 1, lb.max() + 1
rows = []
for i in range(a.nboot + 1):
    if i == 0:
        wa, wb = np.ones(len(la)), np.ones(len(lb))
    else:
        ca = np.bincount(rng_a.integers(0, ka, ka), minlength=ka).astype(float)
        cb = ca if same else np.bincount(rng_b.integers(0, kb, kb), minlength=kb).astype(float)
        wa, wb = ca[la], cb[lb]
    (ga_, ra_), (gb_, rb_) = gaps(clus[a.a], wa), gaps(clus[a.b], wb)
    rows.append((gb_ - ga_, rb_ - ra_))
rows = np.array(rows)
out["cluster_bootstrap"] = dict(cluster=clus[a.a]["cname"], paired=bool(same), n_clusters_a=int(ka), n_clusters_b=int(kb),
                                **{k: dict(did=float(rows[0, j]), ci=[float(np.percentile(rows[1:, j], 2.5)),
                                                                      float(np.percentile(rows[1:, j], 97.5))],
                                           se=float(rows[1:, j].std(ddof=1)))
                                   for j, k in enumerate(("daurc", "rel80"))})
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(ROOT, "runs", a.run, f"did_{a.a}_vs_{a.b}_{a.main}_vs_{a.ref}.json"), "w"), indent=1)
