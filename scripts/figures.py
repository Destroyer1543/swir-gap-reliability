"""Paper figures (matplotlib -> PDF/PNG). Fixed method->color mapping across all figures
(categorical slots in fixed order; reference curves in neutral grays)."""
import argparse, glob, json, os
import numpy as np
import matplotlib
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evirest.evaluation.metrics import load_dump, risk_curve, RET
MAIN_RUN = os.environ.get("EVIREST_MAIN_RUN", "ev_main")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {"evid_rm": "#2a78d6", "feat": "#eb6834", "ens": "#1baf7a", "geom": "#eda100", "evid": "#e87ba4",
         "feat_rm": "#6250d6", "dis": "#008300", "const": "#8a8984", "oracle": "#3b3a37", "random": "#b9b8b2",
         "feat_tta": "#c23b3b"}
LABEL = {"evid_rm": "Evidence + re-mask audit (ours)", "evid": "Spectral evidence only", "feat": "Learned features + geometry",
         "ens": "3-member ensemble spread", "geom": "Geometry only", "const": "Constant scale",
         "oracle": "Oracle (true error)", "random": "Random", "feat_rm": "Features + re-mask audit",
         "dis": "Local–neural disagreement", "feat_tta": "Features + TTA spread (equal budget)"}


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


def curves(d, err, scores):
    out = {}
    for n, s in scores.items():
        cs = []
        for b in (0, 1):
            m = (d["band"] == b) & ~np.isnan(err)
            cs.append(risk_curve(err[m], s[m]))
        out[n] = np.mean(cs, 0)
    return out


def load_merged(runs, tag):
    """Merge score columns of several dumps of the SAME split/masks (verified identical entries)."""
    d = load_dump(os.path.join(ROOT, "runs", runs[0], f"dump_{tag}.npz"))
    for r in runs[1:]:
        e = load_dump(os.path.join(ROOT, "runs", r, f"dump_{tag}.npz"))
        assert len(e["x"]) == len(d["x"]) and np.array_equal(e["x"], d["x"]) and np.array_equal(e["chip"], d["chip"])
        for k in e:
            if (k.startswith("s_") or k in ("ens_std", "ens_mean")) and k not in d:
                d[k] = e[k]
    return d


def fig_risk(run, tag, methods, out):
    d = load_merged(run.split(","), tag)
    err = np.abs(d["xhat"] - d["x"])
    sc = {m: (d["ens_std"] if m == "ens" else d[f"s_{m}"]) for m in methods if m not in ("oracle", "random")}
    sc["oracle"] = err
    sc["random"] = np.random.default_rng(0).random(len(err))
    with np.errstate(divide="ignore", invalid="ignore"):
        gerr = np.abs((d["nir"] - d["xhat"]) / (d["nir"] + d["xhat"]) - (d["nir"] - d["x"]) / (d["nir"] + d["x"]))
    ok = (d["nir"] + d["x"] >= 0.05) & (d["nir"] + d["xhat"] >= 0.05)
    gerr = np.where(ok, gerr, np.nan)
    gsc = {m: (2 * np.abs(d["nir"]) / np.maximum(d["nir"] + d["xhat"], 0.05) ** 2 * s if m not in ("oracle", "random") else s)
           for m, s in sc.items()}
    gsc["oracle"] = np.nan_to_num(gerr, nan=0)
    C1, C2 = curves(d, err, sc), curves(d, gerr, gsc)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    for ax, C, yl, scale in ((axes[0], C1, "SWIR MAE of retained (×10⁻³ refl.)", 1e3),
                             (axes[1], C2, "NDMI/NBR MAE of retained (×10⁻³)", 1e3)):
        for m in list(C):
            ls = "--" if m == "oracle" else (":" if m == "random" else "-")
            ax.plot(RET * 100, C[m] * scale, color=COLOR[m], lw=2.4 if m == "evid_rm" else
                    (1.8 if m in ("evid", "feat", "ens", "geom", "feat_rm") else 1.4), ls=ls, label=LABEL[m],
                    zorder=4 if m == "evid_rm" else 3)
        ax.set_xlabel("Retained fraction of reconstructed values (%)")
        ax.set_ylabel(yl)
        ax.invert_xaxis()
        style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{out}.{ext}"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", default="test_primary")
    ap.add_argument("--methods", default="const,geom,feat,ens,evid,oracle,random")
    ap.add_argument("--out", default="risk_retention")
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    fig_risk(a.run, a.tag, a.methods.split(","), a.out)


def fig_calibration(out="fig_calibration"):
    """Dot plot: pixel-90 coverage and interval score per condition (frozen PRIMARY calibrator)."""
    conds = [("test_primary", "In-distribution"), ("geo_primary", "South America"),
             ("test_stress", "Wider gaps"), ("geo_stress", "S. America + wider gaps")]
    methods = ["const", "geom", "feat", "feat_rm", "evid", "evid_rm"]
    rep = {c: json.load(open(os.path.join(ROOT, "runs", MAIN_RUN, f"report_{c}.json")))["conformal"] for c, _ in conds}
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
    ys = np.arange(len(conds))[::-1]
    offs = np.linspace(-0.28, 0.28, len(methods))
    for ax, key, xl in ((axes[0], "coverage", "Pixel 90% interval coverage"),
                        (axes[1], "interval_score", "Interval score ×10³ (lower is better)")):
        if key == "coverage":
            ax.axvline(0.9, color=INK2, lw=1, ls="--")
            ax.text(0.9, len(conds) - 0.45, " nominal", color=INK2, fontsize=7, va="bottom")
        for j, m in enumerate(methods):
            vals = [rep[c][m]["pixel_90"][key] * (1e3 if key == "interval_score" else 1) for c, _ in conds]
            ax.scatter(vals, ys + offs[j], s=34, color=COLOR[m], edgecolor="white", linewidth=1.2, zorder=3,
                       label=LABEL[m])
        ax.set_xlabel(xl)
        style(ax)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([n for _, n in conds], fontsize=8, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{out}.{ext}"), dpi=200)
    plt.close(fig)


def fig_width(out="fig_width"):
    """Pixel-90 coverage and MAE@80 vs gap width (stripes), frozen PRIMARY calibrator."""
    rows = [r for r in json.load(open(os.path.join(ROOT, "runs", MAIN_RUN, "width_profile.json"))) if r["fam"] == "stripes"]
    rows.sort(key=lambda r: r["w"])
    wm = np.array([r["w"] * 20 for r in rows])
    heads = ["geom", "feat", "feat_rm", "evid", "evid_rm"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
    for h in heads:
        lw = 2.4 if h == "evid_rm" else 1.6
        axes[0].plot(wm, [r[f"cov_{h}"] for r in rows], "-o", color=COLOR[h], lw=lw, ms=4.5, label=LABEL[h],
                     zorder=4 if h == "evid_rm" else 3)
        base = np.array([r["m80_feat"] for r in rows])
        axes[1].plot(wm, 100 * (np.array([r[f"m80_{h}"] for r in rows]) - base) / base, "-o", color=COLOR[h], lw=lw,
                     ms=4.5, label=LABEL[h], zorder=4 if h == "evid_rm" else 3)
    axes[0].axhline(0.9, color=INK2, lw=1, ls="--")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(wm)
        ax.set_xticklabels([f"{int(w)}" for w in wm])
        ax.axvspan(wm.min() * 0.8, 160 * 1.2, color="#f1f0ec", zorder=0)
        ax.set_xlabel("Stripe width (m) — shaded: widths seen in training")
        style(ax)
    axes[0].set_ylabel("Pixel 90% interval coverage")
    axes[1].set_ylabel("Δ MAE@80% vs learned features (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{out}.{ext}"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- review round 3 (claims v3.1 §6.2-6.3)
# Untrained calibrated scores share the hue of the trained arm that uses the same evidence, drawn hollow.
SCORE_STYLE = {"feat": (COLOR["feat"], "o", True), "feat_tta": (COLOR["feat_tta"], "o", True),
               "evid": (COLOR["evid"], "o", True), "feat_rm": (COLOR["feat_rm"], "o", True),
               "rm": (COLOR["feat_rm"], "D", True), "evid_rm": (COLOR["evid_rm"], "o", True),
               "raw_dis": (COLOR["dis"], "o", False), "raw_var": (COLOR["evid"], "s", False),
               "raw_rm": (COLOR["feat_rm"], "s", False), "raw_audit": (COLOR["evid"], "^", False),
               "raw_fit": (INK2, "D", False)}
SCORE_LABEL = {"feat": "Learned features", "feat_tta": "Features + TTA spread", "evid": "Features + spectral evidence",
               "feat_rm": "Features + re-mask audit", "rm": "Re-mask audit + geometry (trained)",
               "evid_rm": "Full diagnostics (evid_rm)", "raw_dis": "Untrained |local − U-Net| (calibrated)",
               "raw_var": "Untrained local-model SD (calibrated)", "raw_rm": "Untrained re-mask error (calibrated)",
               "raw_audit": "Untrained local-model audit error (calibrated)",
               "raw_fit": "Fitted log-linear mapping of raw scores (calibrated)"}


def _jr(rel):
    p = os.path.join(ROOT, "runs", rel)
    return json.load(open(p)) if os.path.exists(p) else None


def _mark(ax, x, y, arm, **kw):
    c, m, filled = SCORE_STYLE[arm]
    ax.scatter([x], [y], s=46 if arm == "evid_rm" else 36, marker=m, facecolor=c if filled else "none", edgecolor=c,
               linewidth=1.6, zorder=(4 if arm == "evid_rm" else 3) if filled else 5, label=SCORE_LABEL[arm], **kw)


def fig_value(out="fig_value_v3"):
    """S2: inference cost (× learned-feature head, fastest timing run) vs ranking and pixel-90 coverage, trained heads and
    calibrated untrained scores (claims §6.3, T11). Same sources as paper/build_v3_tables.py."""
    runs = [f for f in glob.glob(os.path.join(ROOT, "runs", "ev3", "timing_r*.json")) if not f.endswith(".prov.json")]
    tim = min((json.load(open(f)) for f in runs), key=lambda t: t["method_ms_per_chip"]["evid_rm"])
    mm, st = tim["method_ms_per_chip"], tim["ms_per_chip"]
    cost = dict(feat=mm["feat"], feat_tta=mm["feat_tta"], evid=mm["evid"], feat_rm=mm["feat_rm"], evid_rm=mm["evid_rm"],
                rm=st["unet"] + st["geom"] + st["remask"] + st["head_feat_rm"], raw_dis=st["unet"] + st["local"],
                raw_var=st["unet"] + st["local"], raw_rm=st["unet"] + st["remask"], raw_audit=st["unet"] + st["local"],
                raw_fit=st["unet"] + st["local"] + st["remask"])
    cost = {k: v / mm["feat"] for k, v in cost.items()}
    arms = list(SCORE_STYLE)
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.6))
    for ax, t, ttl in ((axes[0, 0], "test_primary", "Familiar masks: ranking"), (axes[0, 1], "test_stress", "Wider gaps: ranking")):
        pt = _jr(f"ev3_raw/spatialboot_{t}_evid_rm.json")["point"]
        rel = {a: 1.0 / (1.0 - pt.get(f"rel_mae80_{a}", 0.0)) for a in arms}  # MAE@80 relative to evid_rm
        for a in arms:
            _mark(ax, cost[a], 100 * (rel[a] / rel["feat"] - 1), a)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_ylabel("MAE@80 vs learned features (%)\n(lower is better)")
        ax.set_title(ttl, fontsize=9, color=INK, loc="left")
    for ax, t, ttl in ((axes[1, 0], "test_stress", "Wider gaps: calibration"), (axes[1, 1], "test_block2d", "2-D blocks: calibration")):
        cd = _jr(f"ev3_raw/confdetail_{t}_calcal_primary.json")["heads"]
        for a in arms:
            _mark(ax, cost[a], cd[a]["draws"]["cov_ge"]["mean"], a)
        ax.axhline(0.9, color=INK2, lw=1, ls="--")
        ax.text(7.35, 0.9, "nominal ", color=INK2, fontsize=7, va="bottom", ha="right")
        ax.set_ylabel("Pixel 90% interval coverage")
        ax.set_title(ttl, fontsize=9, color=INK, loc="left")
    for ax in axes.ravel():
        ax.set_xlabel("Inference cost (× learned-feature head)")
        ax.set_xlim(0.5, 7.4)
        style(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{out}.{ext}"), dpi=200)
    plt.close(fig)


def fig_value_modis(out="fig_value_modis_v3"):
    """Genuine Aqua, pseudo-dead b6: MAE@80 change of each score relative to evid_rm with whole-tile 95% CI, for the
    adapted and the two mismatched predictors (claims §6.3, T11b)."""
    preds = [("aq", "pmod_aq (Aqua-adapted)"), ("mod_b6", "pmod_b6 (Terra, defect-aware)"), ("mod", "pmod_s0 (Terra, mismatched)")]
    arms = [a for a in SCORE_STYLE if a != "evid_rm"]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.4), sharey=True)
    ys = np.arange(len(arms))[::-1]
    for ax, (m, ttl) in zip(axes, preds):
        tb = _jr(f"ev3_{m}_raw/tileboot_test_aquapseudo.json")["tile"]
        for y, a in zip(ys, arms):
            q = tb[f"rel_mae80_{a}"]
            # Δ = (m_a − m_evid_rm)/m_a, as in the tables and claims: > 0 evid_rm better, < 0 the score beats evid_rm
            v, lo, hi = (100 * q[k] for k in ("est", "lo", "hi"))
            c = SCORE_STYLE[a][0]
            ax.plot([lo, hi], [y, y], color=c, lw=1.6, zorder=2)
            _mark(ax, v, y, a)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_title(ttl, fontsize=8.5, color=INK, loc="left")
        style(ax)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([SCORE_LABEL[a] for a in arms], fontsize=7.5, color=INK2)
    fig.supxlabel("Δ MAE@80 = relative improvement of evid_rm over the score (%, whole-tile 95% CI); < 0: the score beats evid_rm",
                  fontsize=8, color=INK2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{out}.{ext}"), dpi=200)
    plt.close(fig)


def fig_transport(out="fig_transport_v3"):
    """Terra b6 transport simulation (claims §6.2, T2f): pseudo-dead coverage, its re-weighted estimate for dead-construction
    targets, and the actual coverage there (whole-tile 95% CI), against the pre-specified ±0.02 tolerance."""
    rows = []
    for m, lab in (("mod_b6", "pmod_b6"), ("aq", "pmod_aq")):
        r = _jr(f"ev3_{m}/deadcheck_test_tsim.json")["coverage"]
        for h in ("feat", "feat_tta", "evid_rm"):
            x = r[h]
            rows.append((f"{lab} · {h}", x["deployed"]["cov"], x["deployed"]["reweighted_depth_x_scale"]["cov"],
                         x["dead_actual"]["deployed"]["cov"], x["tile_bootstrap"]["dead_actual"]))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ys = np.arange(len(rows))[::-1]
    for y, (lab, ps, est, act, tb) in zip(ys, rows):
        ax.fill_betweenx([y - 0.32, y + 0.32], act - 0.02, act + 0.02, color="#f1f0ec", zorder=0,
                         label="Pre-specified tolerance (actual ± 0.02)" if y == ys[0] else None)
        ax.plot([tb["p025"], tb["p975"]], [y, y], color=INK, lw=1.6, zorder=2)
        ax.scatter([act], [y], s=44, color=INK, zorder=4, label="Actual coverage, dead-construction targets (tile 95% CI)" if y == ys[0] else None)
        ax.scatter([est], [y], s=44, marker="D", facecolor="white", edgecolor=COLOR["evid_rm"], linewidth=1.6, zorder=5,
                   label="Re-weighted estimate from pseudo-dead targets" if y == ys[0] else None)
        ax.scatter([ps], [y], s=36, marker="o", facecolor="white", edgecolor="#8a8984", linewidth=1.4, zorder=3,
                   label="Unweighted pseudo-dead coverage" if y == ys[0] else None)
    ax.axhline(2.5, color=GRID, lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8, color=INK2)
    ax.set_xlabel("Pixel 90% interval coverage (calibrated on the pseudo-dead construction)")
    style(ax)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=7.2, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{out}.{ext}"), dpi=200)
    plt.close(fig)
