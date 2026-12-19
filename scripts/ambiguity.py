"""Ambiguous-spectra test (plan Sec. 9.4).

Global spectral ambiguity of an entry = spread (std) of the withheld SWIR band among the k
nearest FIT-split spectra in standardized guidance-band space (training data only; no test
labels used to define it). Restricted to entries where both SWIR bands are hidden (bandset
'same') so the conditioning set is the guidance spectrum alone.

Reports, by ambiguity decile: actual MAE, mean predicted scale per head, and within-decile
Spearman(score, error); plus the top-5% ambiguity stratum (preregistered threshold).
"""
import argparse, json, os
import numpy as np
import torch
from scipy.stats import spearmanr

from evirest.data.dataset import ChipStore, get_stats
from evirest.evaluation.metrics import load_dump
from evirest.config import SWIR
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def reference_set(n=300_000, seed=0):
    st = ChipStore(["fit"], mmap=True)
    rng = np.random.default_rng(seed)
    ci = rng.integers(0, len(st), n)
    r, c = rng.integers(0, 256, n), rng.integers(0, 256, n)
    order = np.argsort(ci)
    ci, r, c = ci[order], r[order], c[order]
    X = np.empty((n, st.X.shape[1]), np.float32)
    V = np.empty(n, bool)
    for u in np.unique(ci):
        m = ci == u
        X[m] = np.asarray(st.X[u])[:, r[m], c[m]].T
        V[m] = np.asarray(st.V[u])[r[m], c[m]]
    return X[V]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--max_entries", type=int, default=400_000)
    a = ap.parse_args()
    d = load_dump(os.path.join(ROOT, "runs", a.run, f"dump_{a.test}.npz"))
    mean, std = get_stats()
    G = SWIR[0]
    ref = reference_set()
    rng = np.random.default_rng(1)
    sel = np.where(d["bandset"] == 2)[0]
    if len(sel) > a.max_entries:
        sel = np.sort(rng.choice(sel, a.max_entries, replace=False))
    dev = torch.device("cuda")
    R = torch.tensor((ref[:, :G] - mean[:G]) / std[:G], device=dev)
    Rs = torch.tensor(ref[:, SWIR], device=dev)
    Q = torch.tensor((d["guide"][sel].astype(np.float32) - mean[:G]) / std[:G], device=dev)
    band = d["band"][sel]
    amb = np.empty(len(sel), np.float32)
    knn_d = np.empty(len(sel), np.float32)
    for s in range(0, len(sel), 4096):
        q = Q[s:s + 4096]
        dist = torch.cdist(q, R)
        v, idx = dist.topk(a.k, largest=False)
        sw = Rs[idx]  # [q,k,2]
        sd = sw.std(1)  # [q,2]
        b = torch.tensor(band[s:s + 4096], device=dev).long()
        amb[s:s + 4096] = sd.gather(1, b[:, None])[:, 0].cpu().numpy()
        knn_d[s:s + 4096] = v[:, -1].cpu().numpy()
    err = np.abs(d["xhat"][sel] - d["x"][sel])
    heads = [k[2:] for k in d if k.startswith("s_")]
    if "ens_std" in d:
        heads.append("ens")
    sc = {h: (d[f"s_{h}"][sel] if h != "ens" else d["ens_std"][sel]) for h in heads}
    dec = np.digitize(amb, np.quantile(amb, np.linspace(0.1, 0.9, 9)))
    rows = []
    for q in range(10):
        m = dec == q
        row = dict(decile=q, amb=float(np.median(amb[m])), n=int(m.sum()), mae=float(err[m].mean()))
        for h in heads:
            row[f"s_{h}"] = float(sc[h][m].mean())
            row[f"rho_{h}"] = float(spearmanr(sc[h][m], err[m]).statistic)
        rows.append(row)
    top = amb >= np.quantile(amb, 0.95)
    summary = dict(n=len(sel), rho_amb_err=float(spearmanr(amb, err).statistic),
                   **{f"rho_amb_s_{h}": float(spearmanr(amb, sc[h]).statistic) for h in heads},
                   **{f"rho_s_err_{h}": float(spearmanr(sc[h], err).statistic) for h in heads},
                   top5_mae=float(err[top].mean()), rest_mae=float(err[~top].mean()),
                   **{f"top5_sratio_{h}": float(sc[h][top].mean() / sc[h][~top].mean()) for h in heads})
    print(json.dumps(summary, indent=1))
    import pandas as pd
    print(pd.DataFrame(rows).to_string(float_format=lambda v: f"{v:.5f}"))
    json.dump(dict(summary=summary, deciles=rows), open(os.path.join(ROOT, "runs", a.run, f"ambiguity_{a.test}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
