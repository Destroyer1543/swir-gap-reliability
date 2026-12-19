"""Main-paper figures on the reference analysis (RESEARCH.md §1.4j). Series keep one colour and one marker in every figure; the
palette passed the dataviz validator (categorical, light surface), and markers carry identity in print and for CVD readers.
usage: figures_final.py [schematic center value mechanism modis]   (writes figures/fig_*_final.{pdf,png})
"""
import json, os, sys
import numpy as np
import matplotlib
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams["pdf.fonttype"] = 42  # embed TrueType, not Type 3 (IEEE PDF eXpress)
plt.rcParams["ps.fonttype"] = 42
PW = 7.16  # IEEE two-column text width, inches: figures are rendered at print size, so font sizes are final

ROOT = "/root/sate"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
FIG = os.path.join(ROOT, "figures")
INK, INK2, GRID, BAND = "#0b0b0b", "#52514e", "#e4e3df", "#f1f0ec"
S = {"evid_rm": ("#2a78d6", "o", "LF+SD+RA (combined)"), "feat": ("#eb6834", "s", "LF (learned features)"),
     "joint": ("#1baf7a", "P", "Joint mean–variance U-Net"), "feat_rm": ("#6250d6", "D", "LF+RA (re-masking audit)"),
     "feat_tta": ("#eda100", "^", "LF+TTA (augmentation)"), "evid": ("#e87ba4", "v", "LF+SD (spectral diagnostics)")}
RAW = {"raw_dis": ("#52514e", "o", "Untrained |local − U-Net|"), "raw_rm": ("#52514e", "s", "Untrained re-mask error"),
       "raw_fit": ("#52514e", "D", "Fitted log-linear (cost derived)"), "raw_gbm": ("#52514e", "^", "Gradient-boosted")}
HEADS = ("feat", "feat_tta", "evid", "feat_rm", "evid_rm")


def jr(rel):
    p = os.path.join(ROOT, "runs", rel)
    return json.load(open(p)) if os.path.exists(p) else None


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def dot(ax, x, y, k, hollow=False, ms=46):
    c, m, lab = {**S, **RAW}[k]
    ax.scatter([x], [y], s=ms, marker=m, facecolor="none" if k in RAW or hollow else c, edgecolor=c, linewidth=1.4, zorder=4, label=lab)


def fig_schematic():
    """Fig. 1, study overview from real data (assets from scripts/fig1_assets.py, no inference).
    (a) One Sentinel-2 test chip under a wider-gap mask, followed through the pipeline: input, reconstruction, re-masking audit,
    calibrated scale, interval and the entries it misses. (b) The gap patterns of the four evidence levels."""
    from matplotlib.colors import to_rgba
    A = np.load(os.path.join(FIG, "assets", "fig1_s2.npz"))
    L7 = np.load(os.path.join(FIG, "assets", "fig1_l7.npz"))
    AQ = np.load(os.path.join(FIG, "assets", "fig1_aqua.npz"))
    T, x, xh, rgb = A["T"], A["x"], A["xhat"], A["rgb"]
    b11 = A["b11_full"].astype(float)
    b11 = b11 * np.nanmedian(x[T] / b11[T])  # store units -> reflectance, matched on the gap pixels
    recon = np.where(T, xh, b11)
    lo, hi = np.percentile(b11, [2, 98])
    hw = A["q_evid_rm"] * A["s_evid_rm"]
    miss = T & (np.abs(xh - x) > hw)
    cov = 1 - miss.sum() / T.sum()
    GAP, TGT, AUD = (0.15, 0.15, 0.15, 0.55), to_rgba("#c2185b", 0.85), to_rgba("#eb6834", 0.9)

    fig = plt.figure(figsize=(PW, 4.1))
    n, w, g, x0 = 5, 0.158, 0.043, 0.012
    ya, ha = 0.555, 0.335
    fig.text(0.0, 0.99, "(a) A fixed reconstructor and its reliability, on one Sentinel-2 test chip", fontsize=8.5, color=INK, va="top")
    titles = ["Input", "Reconstruction", "Re-masking audit", "Reliability scale", "Interval and misses"]
    subs = ["B11 and B12 missing\nin the shaded gap", "fixed U-Net fills the gap,\nobserved pixels kept", "gap pattern shifted onto\nobserved pixels, refilled",
            "half-width $q\\,s$ in the gap\n(darker: wider interval)", f"dark: entries outside $\\hat{{y}} \\pm q\\,s$\n({100 * cov:.0f}% of the gap covered)"]
    axs = []
    for k in range(n):
        ax = fig.add_axes([x0 + k * (w + g), ya, w, ha])
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#b9b8b2"); sp.set_linewidth(0.6)
        ax.set_title(titles[k], fontsize=8, color=INK, pad=3)
        ax.text(0.5, -0.05, subs[k], transform=ax.transAxes, ha="center", va="top", fontsize=6.6, color=INK2, linespacing=1.15)
        axs.append(ax)
    ov = np.zeros((128, 128, 4)); ov[T] = GAP
    axs[0].imshow(rgb); axs[0].imshow(ov)
    axs[1].imshow(recon, cmap="gray", vmin=lo, vmax=hi); axs[1].contour(T.astype(float), [0.5], colors=["#eb6834"], linewidths=0.6)
    sh = np.roll(T, (16, 16), axis=(0, 1)) & ~T
    o3 = np.zeros((128, 128, 4)); o3[T] = (0.6, 0.6, 0.6, 1.0); o3[sh] = AUD
    axs[2].imshow(b11, cmap="gray", vmin=lo, vmax=hi); axs[2].imshow(o3)
    axs[3].imshow(b11, cmap="gray", vmin=lo, vmax=hi, alpha=0.35)
    axs[3].imshow(np.where(T, hw, np.nan), cmap="Purples", vmin=0, vmax=np.nanpercentile(hw, 99))
    o5 = np.ones((128, 128, 4)); o5[..., 3] = 0; o5[T] = (0.86, 0.86, 0.86, 1); o5[miss] = (0.05, 0.05, 0.05, 1)
    axs[4].imshow(b11, cmap="gray", vmin=lo, vmax=hi, alpha=0.35); axs[4].imshow(o5)
    for k in range(n - 1):
        xa = x0 + k * (w + g) + w
        fig.add_artist(matplotlib.patches.FancyArrowPatch((xa + 0.006, ya + ha / 2), (xa + g - 0.006, ya + ha / 2), transform=fig.transFigure,
                                                          arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#8a8984"))

    # ---- (b) evidence levels: titles above, description below, one reference axis underneath
    fig.text(0.0, 0.425, "(b) Gap patterns of the four evidence levels", fontsize=8.5, color=INK, va="top")
    D, Q = AQ["D"], AQ["Q"]
    c = slice(32, 96)  # Aqua: central 64 x 64 crop so the detector stripes are visible
    pan = []
    o = np.zeros((128, 128, 4)); o[A["T_primary"]] = TGT; pan.append((A["rgb"], o, "Sentinel-2", "synthetic gaps in B11, B12"))
    o = np.zeros((128, 128, 4)); o[L7["gap"]] = TGT; pan.append((L7["rgb"], o, "Landsat-7", "real SLC-off pattern on SWIR"))
    o = np.zeros((64, 64, 4)); dd, qq = D[c, c], Q[c, c]; o[dd] = (0.3, 0.3, 0.3, 0.8); o[qq & ~dd] = TGT
    pan.append((AQ["rgb"][c, c], o, "Aqua MODIS band 6", "pseudo-gaps on working detectors"))
    o = np.zeros((64, 64, 4)); o[D[c, c]] = TGT; pan.append((AQ["rgb"][c, c], o, "Aqua MODIS band 6", "dead detectors, no reference"))
    yb, hb, wb = 0.13, 0.215, 0.118
    xs_b = [0.06 + k * 0.245 for k in range(4)]
    for k, (im, ov_, t, sub) in enumerate(pan):
        ax = fig.add_axes([xs_b[k], yb, wb, hb])
        ax.imshow(im); ax.imshow(ov_)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#b9b8b2"); sp.set_linewidth(0.6)
        ax.set_title(t, fontsize=7.6, color=INK, pad=3)
        ax.text(0.5, -0.05, sub, transform=ax.transAxes, ha="center", va="top", fontsize=6.6, color=INK2)
    fig.add_artist(matplotlib.patches.FancyArrowPatch((0.02, 0.045), (0.995, 0.045), transform=fig.transFigure, arrowstyle="-|>",
                                                      mutation_scale=9, lw=0.9, color="#8a8984"))
    fig.text(0.02, 0.02, "from controlled (reference available, scored) ...", fontsize=6.6, color=INK2, va="center")
    fig.text(0.995, 0.02, "... to deployment (no reference, not scored)", fontsize=6.6, color=INK2, va="center", ha="right")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=TGT, label="hidden target pixels"), Patch(color=(0.3, 0.3, 0.3, 0.8), label="dead detectors, unavailable")],
               loc="upper right", bbox_to_anchor=(1.0, 0.435), ncol=2, frameon=False, fontsize=6.8, handlelength=1.2, columnspacing=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_schematic_final.{ext}"), dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_value():
    """Inference cost against error ranking (MAE@80 relative to LF) and cluster-equal interval score, Sentinel-2 test split."""
    runs = [r for r in (jr(f"ev3/timing_all_r{k}.json") for k in (1, 2, 3)) if r]
    tim = min(runs, key=lambda t: t["method_ms_per_chip"]["evid_rm"])
    mm = tim["method_ms_per_chip"]
    cost = {k: mm[k] / mm["feat"] for k in (*HEADS, "joint", "raw_dis", "raw_rm", "raw_gbm")}
    cost["raw_fit"] = (mm["raw_dis"] + mm["raw_rm"] - tim["ms_per_chip"]["unet"]) / mm["feat"]  # derived from measured stages
    keys = (*HEADS, "joint", "raw_dis", "raw_rm", "raw_fit", "raw_gbm")
    fig, axes = plt.subplots(2, 2, figsize=(PW, 5.6))
    for ax, t, ttl in ((axes[0, 0], "test_primary", "(a) Familiar masks: ranking"), (axes[0, 1], "test_stress", "(b) Wider gaps: ranking")):
        pt = jr(f"ev3_raw/spatialboot_{t}_evid_rm.json")["point"]
        rel = {a: 1.0 / (1.0 - pt.get(f"rel_mae80_{a}", 0.0)) for a in keys if a not in ("joint", "raw_gbm")}  # MAE@80 / MAE@80(evid_rm)
        J = jr(f"ev3_joint/jointcmp_{t}.json")["selective"]
        G = jr(f"ev3_raw/rawgbm_{t}.json")["ranking"]["mae80"]
        y = {a: 100 * (rel[a] / rel["feat"] - 1) for a in rel}
        y["joint"] = 100 * (J["joint"]["mae80"] / J["feat"]["mae80"] - 1)
        y["raw_gbm"] = 100 * (G["raw_gbm"] / G["feat"] - 1)
        for a in keys:
            dot(ax, cost[a], y[a], a)
        ax.axhline(0, color=INK2, lw=0.9)
        ax.set_ylabel("MAE@80 relative to LF (%)", fontsize=8)
        ax.set_title(ttl, fontsize=9, color=INK, loc="left")
    for ax, t, ttl in ((axes[1, 0], "test_stress", "(c) Wider gaps: interval score"), (axes[1, 1], "test_block2d", "(d) 2-D blocks: interval score")):
        hh = jr(f"ev3_raw/refis_{t}.json")["cluster"]["heads"]
        for a in keys:
            dot(ax, cost[a], 1e3 * hh[a]["is_ce"]["mean"], a)
        ax.set_ylabel("Interval score (×10⁻³)", fontsize=8)
        ax.set_title(ttl, fontsize=9, color=INK, loc="left")
    for ax in axes.ravel():
        ax.set_xlabel("Inference cost (× LF head)", fontsize=8)
        style(ax)
    for ax in axes[0]:
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.06 * (hi - lo), hi + 0.08 * (hi - lo))
    lo = min(ax.get_ylim()[0] for ax in axes[1]); hi = max(ax.get_ylim()[1] for ax in axes[1])
    for ax in axes[1]:
        ax.set_ylim(lo, hi)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save(fig, "fig_value_final")


def fig_center():
    """The visual centre of the paper: coverage vs gap severity above the training x calibration factorial."""
    fig = plt.figure(figsize=(PW, 5.7))
    gs = fig.add_gridspec(2, 3, height_ratios=(1.05, 1), left=0.075, right=0.985, top=0.95, bottom=0.2, hspace=0.5, wspace=0.09)
    W = (1, 2, 4, 8, 16, 32, 64)
    wm = np.array([20 * w for w in W])
    ax = fig.add_subplot(gs[0, :])
    ser = {k: [] for k in (*HEADS, "joint")}
    for w in W:
        r = jr(f"ev3/confdetail_test_stripes_w{w}_calcal_primary_cumacro2deg.json")["heads"]
        for h in HEADS:
            ser[h].append(r[h]["draws"]["cov_ce"]["mean"] if h in r else np.nan)
        ser["joint"].append(jr(f"ev3_joint/jointcmp2_test_stripes_w{w}_cal_primary_vs_ev3.json")["calibration_cluster"]["joint"]["cov_ce"]["mean"])
    ax.axvspan(wm.min() * 0.8, 160 * 1.2, color=BAND, zorder=0)
    for k, v in ser.items():
        c, m, lab = S[k]
        ax.plot(wm, v, "-", color=c, lw=1.9, marker=m, ms=5.2, mec=c, mfc=c, label=lab, zorder=4 if k == "evid_rm" else 3)
    ax.axhline(0.9, color=INK2, lw=0.9, ls="--")
    ax.set_xscale("log", base=2)
    ax.set_xticks(wm)
    ax.set_xticklabels([str(int(w)) for w in wm])
    ax.minorticks_off()
    ax.set_xlabel("Stripe width (m)", fontsize=8)
    ax.set_ylabel("Pixel-90 coverage", fontsize=8)
    ax.set_title("(a) Heads fitted and calibrated on narrow gaps", fontsize=9, color=INK, loc="left")
    style(ax)
    T = (("test_stress", "(b) Wider gaps"), ("test_block2d", "(c) 2-D blocks"), ("test_stripes_w64", "(d) 1.28 km stripes"))
    C = (("ev3_tc_p", "cal_primary", "N / N"), ("ev3_tc_p", "cal_broad", "N / B"), ("ev3_tc_b", "cal_primary", "B / N"), ("ev3_tc_b", "cal_broad", "B / B"))
    first = None
    for n, (t, ttl) in enumerate(T):
        ax = fig.add_subplot(gs[1, n], sharey=first)
        first = first or ax
        for i, (run, cal, _) in enumerate(C):
            hh = jr(f"{run}/confdetail_{t}_cal{cal}_cumacro2deg.json")["heads"]
            for k, h in enumerate(HEADS):
                d_ = hh[h]["draws"]["cov_ce"]
                ax.plot([i + (k - 2) * 0.13] * 2, [d_["p05"], d_["p95"]], color=S[h][0], lw=0.8, alpha=0.45, zorder=2)
                dot(ax, i + (k - 2) * 0.13, d_["mean"], h, ms=22)
            jf = (jr(f"ev3_joint/jointcmp_{t}.json") or jr(f"ev3_joint/jointcmp2_{t}_cal_primary_vs_ev3.json")) if i == 0 else \
                jr(f"ev3_joint/jointcmp2_{t}_cal_broad_vs_ev3_tc_p.json") if i == 1 else \
                jr(f"ev3_joint_broad/jointcmp2_{t}_cal_broad_vs_ev3_tc_b.json") if i == 3 else None
            if jf:
                v = jf["calibration_cluster"]["joint"]["cov_ce"]["mean"]
                if i == 3:
                    c_, m_, _ = S["joint"]
                    ax.scatter([i + 0.39], [v], s=26, marker=m_, facecolor="none", edgecolor=c_, linewidth=1.4, zorder=4,
                               label="Joint U-Net, broad-mask fit")
                else:
                    dot(ax, i + 0.39, v, "joint", ms=22)
        ax.axhline(0.9, color=INK2, lw=0.9, ls="--")
        ax.set_xticks(range(4))
        ax.set_xticklabels([c[2] for c in C], fontsize=8)
        ax.set_xlabel("Head fitting / calibration masks", fontsize=8)
        ax.set_xlim(-0.6, 3.6)
        ax.set_title(ttl, fontsize=9, color=INK, loc="left")
        style(ax)
        ax.grid(False, axis="x")
        if n:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Pixel-90 coverage", fontsize=8)
    h, l = fig.axes[0].get_legend_handles_labels()
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h += [Patch(color=BAND), Line2D([], [], color=INK2, lw=0.9, ls="--")]
    l += ["widths seen in fitting and calibration", "nominal coverage 0.90"]
    for ax_ in fig.axes[1:]:
        for hh, ll in zip(*ax_.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, labelcolor=INK, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_center_final")


def fig_mechanism():
    m = jr("ev3/mechanism.json")
    T = (("test_primary", "(a) Familiar masks"), ("test_stress", "(b) Wider gaps"), ("test_block2d", "(c) 2-D blocks"), ("test_stripes_w64", "(d) 1.28 km stripes"))
    fig, axes = plt.subplots(1, 4, figsize=(PW, 2.8), sharey=True)
    order = ["1", "2", "3-4", "5-8", "9-16", "17-32", ">32"]
    for ax, (t, ttl) in zip(axes, T):
        for k in (*HEADS, "joint"):
            if k not in m[t]:
                continue
            b = {x["depth"]: x["q90_ratio"] for x in m[t][k]["bins"]}
            xs = [i for i, d in enumerate(order) if d in b]
            c, mk, lab = S[k]
            ax.plot(xs, [b[order[i]] for i in xs], "-", color=c, lw=1.8, marker=mk, ms=4.5, mec=c, mfc=c, label=lab)
        ax.axhline(1, color=INK2, lw=0.9, ls="--")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(["1", "2", "3-4", "5-8", "9-16", "17-32", ">32"], fontsize=7, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_xlabel("Depth into gap (px)", fontsize=8)
        ax.set_title(ttl, fontsize=9, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("q90(|e|/s) / q", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h.append(Line2D([], [], color=INK2, lw=0.9, ls="--")); l.append("ratio 1: scale keeps pace with error")
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    save(fig, "fig_mechanism_final")


def fig_modis():
    """Aqua ranking (relative MAE@80 improvement of evid_rm over each score, whole-tile 95% CI, Table 3 arms plus feat_rm) with
    the paper palette, and the Terra transport check."""
    preds = [("aq", "(a) Aqua-adapted"), ("mod_b6", "(b) Terra, defect-aware"), ("mod", "(c) Terra, mismatched")]
    arms = ["feat", "feat_tta", "evid", "feat_rm", "raw_dis", "raw_rm", "raw_fit", "raw_gbm"]
    lab = {**{k: v[2] for k, v in S.items()}, **{k: v[2] for k, v in RAW.items()}}
    lab["raw_fit"] = "Fitted log-linear"
    fig, axes = plt.subplots(1, 3, figsize=(PW, 2.9), sharey=True)
    ys = np.arange(len(arms))[::-1]
    for ax, (m, ttl) in zip(axes, preds):
        tb = jr(f"ev3_{m}_raw/tileboot_test_aquapseudo.json")["tile"]
        gb = jr(f"ev3_{m}_raw/rawgbm_test_aquapseudo.json")["ranking"]["raw_gbm_vs_evid_rm"]
        for y, a in zip(ys, arms):
            q = gb if a == "raw_gbm" else tb[f"rel_mae80_{a}"]
            v, lo, hi = (100 * q[k] for k in ("est", "lo", "hi"))
            c = {**S, **RAW}[a][0]
            ax.plot([lo, hi], [y, y], color=c, lw=1.5, zorder=2)
            dot(ax, v, y, a, ms=34)
        ax.axvline(0, color=INK2, lw=0.9)
        ax.set_title(ttl, fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("Δ MAE@80 vs LF+SD+RA (%)", fontsize=8)
        style(ax)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([lab[a] for a in arms], fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "fig_value_modis_final")
    rows = []
    for m, lab in (("mod_b6", "Terra, defect-aware"), ("aq", "Aqua-adapted")):
        r = jr(f"ev3_{m}/deadcheck_test_tsim.json")["coverage"]
        for h, hl in (("feat", "LF"), ("feat_tta", "LF+TTA"), ("evid_rm", "LF+SD+RA")):
            x = r[h]
            rows.append((f"{lab}:\n{hl}", x["deployed"]["reweighted_depth_x_scale"]["cov"], x["dead_actual"]["deployed"]["cov"],
                         x["tile_bootstrap"]["dead_actual"], x["tile_bootstrap"]["reweighted"]))
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    ys = np.arange(len(rows))[::-1]
    for y, (lab, est, act, tb, te) in zip(ys, rows):
        ax.fill_betweenx([y - 0.34, y + 0.34], act - 0.02, act + 0.02, color=BAND, zorder=0, label="tolerance: actual ± 0.02" if y == ys[0] else None)
        ax.plot([tb["p025"], tb["p975"]], [y, y], color=INK, lw=1.4, zorder=2)
        ax.plot([te["p025"], te["p975"]], [y + 0.18, y + 0.18], color=INK2, lw=0.9, zorder=2)
        ax.scatter([act], [y], s=30, color=INK, zorder=4, label="actual coverage on dead-pattern targets (tile 95% CI)" if y == ys[0] else None)
        ax.scatter([est], [y + 0.18], s=30, marker="D", facecolor="white", edgecolor=INK2, linewidth=1.2, zorder=5, label="re-weighted estimate from pseudo-gaps (tile 95% CI)" if y == ys[0] else None)
    ax.axvline(0.9, color=INK2, lw=0.9, ls="--", label="nominal coverage 0.90")
    ax.axhline(2.5, color=GRID, lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.5, color=INK2)
    ax.set_xlabel("Pixel-90 coverage", fontsize=8)
    style(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=1, frameon=False, fontsize=7, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    save(fig, "fig_transport_final")


if __name__ == "__main__":
    do = sys.argv[1:] or ["schematic", "center", "value", "mechanism", "modis"]
    for n in do:
        globals()[f"fig_{n}"]()
        print("wrote", n, flush=True)
