"""Figure: equal gap geometry, different available evidence.

Selection rule (fixed before looking at errors): apply ONE fixed mask (stripes, width 8 px = 160 m,
both SWIR bands, fixed seed) to the first N chips of the split; summarize each chip's available
evidence by the mean spectral-audit error over its hidden B11 entries; show the chips at the 10th
and 90th percentile of that summary (from different groups). True errors are never used to choose.
"""
import argparse, os
import numpy as np
import torch
import matplotlib
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evirest.data.dataset import ChipStore, MaskedChips, get_stats
from evirest.data import gaps
from evirest.pipeline import load_point, frozen_step
from evirest.models.scale import ScaleHead, assemble, parse_variant, VARIANTS
from evirest.evidence.local import FEATURE_NAMES
from evirest.config import SWIR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK2 = "#52514e"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--point", required=True)
    ap.add_argument("--heads", required=True)
    ap.add_argument("--variants", default="feat,evid_rm")
    ap.add_argument("--rank", type=int, default=5)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--out", default="examples")
    ap.add_argument("--family", default="stripes")
    ap.add_argument("--width", type=int, default=8, help="-1: family default")
    ap.add_argument("--spec", default="primary")
    a = ap.parse_args()
    dev = torch.device("cuda")
    mean_np, std_np = get_stats()
    mean, std = torch.tensor(mean_np, device=dev), torch.tensor(std_np, device=dev)
    models = [load_point(a.point, dev)]
    vs = a.variants.split(",")
    heads = {}
    for v in vs:
        src = [r for r in a.heads.split(",") if os.path.exists(os.path.join(ROOT, "runs", r, f"head_{v}.pt"))][0]
        ck = torch.load(os.path.join(ROOT, "runs", src, f"head_{v}.pt"), map_location="cpu", weights_only=False)
        h = ScaleHead(ck["cin"], 0.005 * std_np[SWIR], **ck.get("arch", {})); h.load_state_dict(ck["state"]); heads[v] = h.to(dev).eval()
    st = ChipStore([a.split])
    mk = dict(family=a.family, bandset="same", **({} if a.width < 0 else dict(width=a.width)))
    ds = MaskedChips(st, gaps.SPECS[a.spec], seed_base=0, with_geom=True, index=np.arange(min(a.n, len(st))),
                     mask_kw=mk, fixed_seed=777)
    dl = torch.utils.data.DataLoader(ds, batch_size=32, num_workers=6)
    summ, keep = [], []
    need_rm = any(VARIANTS[parse_variant(v)[0]][4] for v in vs)
    for b in dl:
        with torch.no_grad():
            o = frozen_step(b, st, models, mean, std, dev, a.rank, need_evid=True, need_remask=need_rm)
            sc = {v: heads[v](assemble(parse_variant(v)[0], o["h"], o["geom"], o["evid"], None, o.get("remask"), o.get("tex")))
                  for v in vs}
        T = o["T"][:, 0]
        ev = o["evid"][:, 0, FEATURE_NAMES.index("log_audit_med")]
        for i in range(len(T)):
            if T[i].sum() < 100:
                continue
            summ.append(float(ev[i][T[i]].mean()))
            keep.append(dict(idx=int(b["idx"][i]), x=b["x"][i].cpu().numpy(), T=T[i].cpu().numpy(),
                             xhat=o["xhat"][i, 0].cpu().numpy(), xs=o["x"][i, 0].cpu().numpy(),
                             **{f"s_{v}": sc[v][i, 0].cpu().numpy() for v in vs}))
    summ = np.array(summ)
    lo, hi = np.argsort(summ)[int(0.1 * len(summ))], np.argsort(summ)[int(0.9 * len(summ))]
    groups = st.df.group_id.values
    if groups[keep[lo]["idx"]] == groups[keep[hi]["idx"]]:
        hi = np.argsort(summ)[int(0.9 * len(summ)) - 1]
    picks = [("Strong local evidence (low audit error)", keep[lo]), ("Weak local evidence (high audit error)", keep[hi])]
    cols = ["RGB", "B11 reference", "B11 reconstruction", "|error|"] + [f"scale: {v}" for v in vs]
    fig, axes = plt.subplots(2, len(cols), figsize=(2.3 * len(cols), 5.0))
    emax = max(np.percentile(np.abs(k["xhat"] - k["xs"])[k["T"]], 99) for _, k in picks)
    smax = max(np.percentile(k[f"s_{v}"][k["T"]], 99) for _, k in picks for v in vs)
    for r, (title, k) in enumerate(picks):
        x = k["x"][:, 64:192, 64:192]
        rgb = np.clip(x[[2, 1, 0]].transpose(1, 2, 0) * 3.5, 0, 1)
        lo_, hi_ = np.percentile(k["xs"], [1, 99])
        gapm = np.ma.masked_where(~k["T"], k["T"])
        panels = [rgb, k["xs"], k["xhat"], np.where(k["T"], np.abs(k["xhat"] - k["xs"]), np.nan)] + \
                 [np.where(k["T"], k[f"s_{v}"], np.nan) for v in vs]
        for c, img in enumerate(panels):
            ax = axes[r, c]
            if c == 0:
                ax.imshow(img)
                ax.imshow(gapm, cmap="Reds", alpha=0.35, vmin=0, vmax=1)
            elif c in (1, 2):
                ax.imshow(img, cmap="gray", vmin=lo_, vmax=hi_)
            else:
                ax.imshow(img, cmap="Blues", vmin=0, vmax=(emax if c == 3 else smax))
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=8, color=INK2)
        e = np.abs(k["xhat"] - k["xs"])[k["T"]].mean()
        axes[r, 0].set_ylabel(f"{title}\nB11 MAE {e * 1e3:.1f}×10⁻³", fontsize=7.5, color=INK2)
    geo = {"stripes": f"{20 * a.width} m stripe" if a.width > 0 else "stripe", "block2d": "2-D block",
           "bursts": "burst", "isolated": "isolated-pixel"}.get(a.family, a.family)
    fig.suptitle(f"Identical {geo} gaps in B11+B12; chips chosen by available evidence only", fontsize=9, color=INK2)
    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "figures", f"{a.out}.{ext}"), dpi=200)
    print("saved", a.out, "chips", keep[lo]["idx"], keep[hi]["idx"])


if __name__ == "__main__":
    main()
