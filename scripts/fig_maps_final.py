"""Example maps for the paper: one chip where the narrow-gap learned-feature intervals hold and one where they miss, under a
2-D block mask (a gap family absent from head fitting and calibration). Selection never uses errors: the two chips are the 10th
and 90th percentile of the local spectral audit error (available-pixel evidence only) among the first N test chips, as in
fig_examples.py. Columns: RGB with the gap, B11 reference, reconstruction, |error| with gap depth contours, calibrated half-width
of feat and evid_rm (reference cluster-unit quantile q, mean over draws), and misses (|e| > q s) of each.
usage: fig_maps_final.py --point plong_s0 --heads fh3_main,fh3_rm   (writes figures/fig_maps_final.{pdf,png})
"""
import argparse, json, os
import numpy as np
import torch
import matplotlib
from evirest import provenance
provenance.track()
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
from scipy.ndimage import distance_transform_edt

from evirest.data.dataset import ChipStore, MaskedChips, get_stats
from evirest.data import gaps
from evirest.pipeline import load_point, frozen_step
from evirest.models.scale import ScaleHead, assemble, parse_variant, VARIANTS
from evirest.evidence.local import FEATURE_NAMES
from evirest.config import SWIR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, INK2 = "#0b0b0b", "#52514e"
CF, CE = "#eb6834", "#2a78d6"  # feat, evid_rm (paper palette)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--point", default="plong_s0")
    ap.add_argument("--heads", default="fh3_main,fh3_rm")
    ap.add_argument("--rank", type=int, default=5)
    ap.add_argument("--n", type=int, default=320)
    ap.add_argument("--family", default="block2d")
    ap.add_argument("--spec", default="stress")
    ap.add_argument("--cd", default="runs/ev3/confdetail_test_block2d_calcal_primary_cumacro2deg.json")
    ap.add_argument("--out", default="fig_maps_final")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--plot_only", action="store_true", help="re-plot from figures/assets/fig_maps_picks.npz (no inference)")
    a = ap.parse_args()
    vs = ["feat", "evid_rm"]
    q = {v: json.load(open(os.path.join(ROOT, a.cd)))["heads"][v]["draws"]["q_px"]["mean"] for v in vs}
    cache = os.path.join(ROOT, "figures", "assets", "fig_maps_picks.npz")
    if a.plot_only:
        z = np.load(cache, allow_pickle=True)
        return plot(a, q, [(str(t), k) for t, k in zip(z["titles"], z["picks"])])
    dev = torch.device(a.device)
    mean_np, std_np = get_stats()
    mean, std = torch.tensor(mean_np, device=dev), torch.tensor(std_np, device=dev)
    models = [load_point(a.point, dev)]
    heads = {}
    for v in vs:
        src = [r for r in a.heads.split(",") if os.path.exists(os.path.join(ROOT, "runs", r, f"head_{v}.pt"))][0]
        ck = torch.load(os.path.join(ROOT, "runs", src, f"head_{v}.pt"), map_location="cpu", weights_only=False)
        h = ScaleHead(ck["cin"], 0.005 * std_np[SWIR], **ck.get("arch", {}))
        h.load_state_dict(ck["state"])
        heads[v] = h.to(dev).eval()
    st = ChipStore(["test"])
    ds = MaskedChips(st, gaps.SPECS[a.spec], seed_base=0, with_geom=True, index=np.arange(min(a.n, len(st))),
                     mask_kw=dict(family=a.family, bandset="same"), fixed_seed=777)
    dl = torch.utils.data.DataLoader(ds, batch_size=32, num_workers=6)
    summ, keep = [], []
    for b in dl:
        with torch.no_grad():
            o = frozen_step(b, st, models, mean, std, dev, a.rank, need_evid=True, need_remask=True)
            sc = {v: heads[v](assemble(parse_variant(v)[0], o["h"], o["geom"], o["evid"], None, o.get("remask"), o.get("tex"))) for v in vs}
        T = o["T"][:, 0]
        ev = o["evid"][:, 0, FEATURE_NAMES.index("log_audit_med")]
        for i in range(len(T)):
            if T[i].sum() < 100:
                continue
            summ.append(float(ev[i][T[i]].mean()))
            keep.append(dict(idx=int(b["idx"][i]), x=b["x"][i].cpu().numpy(), T=T[i].cpu().numpy(), xhat=o["xhat"][i, 0].cpu().numpy(),
                             xs=o["x"][i, 0].cpu().numpy(), **{f"s_{v}": sc[v][i, 0].cpu().numpy() for v in vs}))
    summ = np.array(summ)
    order = np.argsort(summ)
    lo, hi = order[int(0.1 * len(summ))], order[int(0.9 * len(summ))]
    groups = st.df.group_id.values
    if groups[keep[lo]["idx"]] == groups[keep[hi]["idx"]]:
        hi = order[int(0.9 * len(summ)) - 1]
    picks = [("(a) strong evidence", keep[lo]), ("(b) weak evidence", keep[hi])]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, titles=np.array([t for t, _ in picks]), picks=np.array([k for _, k in picks], dtype=object))
    plot(a, q, picks)


def plot(a, q, picks):
    vs = ["feat", "evid_rm"]
    cols = ["RGB, gap shaded", "B11 reference", "B11 reconstruction", "|error| (8, 16 px)", "half-width: LF", "half-width: LF+SD+RA", "misses"]
    fig, axes = plt.subplots(2, len(cols), figsize=(7.16, 2.75))
    emax = max(np.percentile(np.abs(k["xhat"] - k["xs"])[k["T"]], 99) for _, k in picks)
    wmax = max(np.percentile(q[v] * k[f"s_{v}"][k["T"]], 99) for _, k in picks for v in vs)
    stats = {}
    for r, (title, k) in enumerate(picks):
        x = k["x"][:, 64:192, 64:192]
        rgb = np.clip(x[[2, 1, 0]].transpose(1, 2, 0) * 3.5, 0, 1)
        lo_, hi_ = np.percentile(k["xs"], [1, 99])
        T = k["T"]
        err = np.abs(k["xhat"] - k["xs"])
        depth = distance_transform_edt(T)
        gapm = np.ma.masked_where(~T, T.astype(float))
        hw = {v: q[v] * k[f"s_{v}"] for v in vs}
        miss = {v: T & (err > hw[v]) for v in vs}
        cov = {v: 1 - miss[v].sum() / T.sum() for v in vs}
        stats[title] = dict(idx=int(k["idx"]), mae=float(err[T].mean()), cov=cov, width={v: float(hw[v][T].mean()) for v in vs})
        panels = [rgb, k["xs"], k["xhat"], np.where(T, err, np.nan), np.where(T, hw["feat"], np.nan), np.where(T, hw["evid_rm"], np.nan), None]
        for c, img in enumerate(panels):
            ax = axes[r, c]
            if c == 0:
                ax.imshow(img); ax.imshow(gapm, cmap="Greys", alpha=0.55, vmin=0, vmax=2)
            elif c in (1, 2):
                ax.imshow(img, cmap="gray", vmin=lo_, vmax=hi_)
                ax.contour(T.astype(float), levels=[0.5], colors=[CF if c == 2 else INK2], linewidths=0.5)
            elif c == 3:
                im_e = ax.imshow(img, cmap="Blues", vmin=0, vmax=emax)
                ax.contour(depth, levels=[8.5, 16.5], colors=[INK2], linewidths=0.5)
            elif c in (4, 5):
                im_w = ax.imshow(img, cmap="Purples", vmin=0, vmax=wmax)
            else:
                base = np.ones((*T.shape, 3)); base[T] = 0.92
                ax.imshow(base)
                mf, me = miss["feat"], miss["evid_rm"]
                ov = np.zeros((*T.shape, 4))
                ov[mf & ~me] = matplotlib.colors.to_rgba(CF); ov[me & ~mf] = matplotlib.colors.to_rgba(CE); ov[mf & me] = matplotlib.colors.to_rgba(INK)
                ax.imshow(ov)
                ax.set_xlabel(f"covered {100 * cov['feat']:.0f}% / {100 * cov['evid_rm']:.0f}%", fontsize=7, color=INK2)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=7, color=INK2)
        axes[r, 0].set_ylabel(f"{title}\nMAE {1e3 * err[T].mean():.1f}×10⁻³", fontsize=7, color=INK2)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.93, bottom=0.2, wspace=0.06, hspace=0.16)
    p3, p4, p5 = axes[1, 3].get_position(), axes[1, 4].get_position(), axes[1, 5].get_position()
    cax1 = fig.add_axes([p3.x0, p3.y0 - 0.075, p3.width, 0.025])
    cb1 = fig.colorbar(im_e, cax=cax1, orientation="horizontal"); cb1.set_label("|error| (reflectance)", fontsize=7, labelpad=1); cb1.ax.tick_params(labelsize=6.5)
    cax2 = fig.add_axes([p4.x0, p4.y0 - 0.075, p5.x1 - p4.x0, 0.025])
    cb2 = fig.colorbar(im_w, cax=cax2, orientation="horizontal"); cb2.set_label("calibrated half-width q·s (reflectance)", fontsize=7, labelpad=1); cb2.ax.tick_params(labelsize=6.5)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=CF, label="missed by LF only"), Patch(color=CE, label="missed by LF+SD+RA only"), Patch(color=INK, label="missed by both")],
               loc="lower left", ncol=1, frameon=False, fontsize=7, labelcolor=INK, bbox_to_anchor=(0.04, -0.02))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "figures", f"{a.out}.{ext}"), dpi=220, bbox_inches="tight", pad_inches=0.02)
    json.dump(dict(q=q, picks=stats), open(os.path.join(ROOT, "figures", f"{a.out}.json"), "w"), indent=1)
    print("saved", a.out, stats)


if __name__ == "__main__":
    main()
