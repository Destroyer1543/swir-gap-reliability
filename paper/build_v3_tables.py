"""All result tables of the v3 package (review round 2), generated from stored JSON of the canonical v3 runs only.

Writes paper/tables_v3_generated.md and paper/manifest_v3.json (every dump behind the tables with its code version,
script hash and checkpoint hashes). Missing inputs are printed as 'pending'.
usage: python3 paper/build_v3_tables.py
"""
import glob, json, math, os, sys
sys.path.insert(0, "/root/sate")
from evirest.provenance import file_sha, compute_version, _sha

R = "/root/sate/runs"
OUT_MD = "/root/sate/paper/tables_v3_generated.md"
OUT_MAN = "/root/sate/paper/manifest_v3.json"
L = []
USED = set()


USED_FILES = set()


def j(p):
    f = f"{R}/{p}"
    if os.path.exists(f):
        USED.add(p.split("/")[0])
        USED_FILES.add(f)
        return json.load(open(f))
    return None


def f3(x, s=1e3, d=2):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{s * x:.{d}f}"


def ci(q, s=100, d=1):
    if q is None:
        return "pending"
    if "lo" in q:
        return f"{s * q['est']:+.{d}f} [{s * q['lo']:.{d}f}, {s * q['hi']:.{d}f}]"
    return f"{s * q['est']:+.{d}f}"


def H(title, cols):
    L.append(f"\n### {title}\n")
    L.append("| " + " | ".join(cols) + " |")
    L.append("|" + "---|" * len(cols))


def row(*cells):
    L.append("| " + " | ".join(str(c) for c in cells) + " |")


def fc(x):
    """3-decimal value, or an explicit dash for an empty population (e.g. nothing abstained)."""
    return "— (none)" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def phi(z):
    return 0.5 * math.erfc(-z / math.sqrt(2))


# ======================================================================= 1. point reconstruction
H("T1 Point reconstruction (hidden SWIR entries; MAE / RMSE ×10⁻³ reflectance; equal B11/B12 unless b6-only)",
  ["run / condition", "U-Net (frozen)", "local PCA", "ridge", "linear interp.", "harmonic"])
P1 = [("ev3", "test_primary", "S2 test"), ("ev3", "geo_primary", "S2 S. America"), ("ev3", "test_stress", "S2 test, wider gaps"),
      ("ev3", "test_block2d", "S2 2-D blocks"), ("ev3_small", "test_primary", "S2 test, 2.5 M U-Net"),
      ("ev3_l7", "test_primary", "Landsat-7 test"), ("ev3_l7", "test_slc_frozencal", "Landsat-7 real SLC geometry"),
      ("ev3_mod", "test_primary", "MODIS Terra synthetic, pmod_s0"), ("ev3_mod_b6", "test_primary", "MODIS Terra synthetic, pmod_b6"),
      ("ev3_mod", "test_aquab6_frozencal", "Terra + real Aqua pattern, pmod_s0"), ("ev3_mod_b6", "test_aquab6_frozencal", "Terra + real Aqua pattern, pmod_b6")]
for m in ("mod", "mod_b6", "aq"):
    for k, lab in (("aquaprodb6", "genuine Aqua, b6 gaps"), ("aquapseudo", "genuine Aqua, pseudo-dead b6"), ("aquaprod", "genuine Aqua, b6+b7 gaps")):
        P1.append((f"ev3_{m}", f"test_{k}", f"{lab}, {dict(mod='pmod_s0', mod_b6='pmod_b6', aq='pmod_aq')[m]}"))
for run, tag, lab in P1:
    r = j(f"{run}/report_{tag}.json")
    if r is None:
        row(lab, "pending", "", "", "", "")
        continue
    p = r["point"]
    row(lab, *[f"{f3(p[k]['mae'])} / {f3(p[k]['rmse'])}" if k in p else "—" for k in ("xhat", "local", "ridge", "lin", "harm")])

# ======================================================================= 2. MODIS
MODELS = [("mod", "pmod_s0 (Terra, synthetic gaps; pre-specified)"), ("mod_b6", "pmod_b6 (Terra, defect-aware)"),
          ("aq", "pmod_aq (genuine Aqua, defect-aware)")]
MCOND = [("test_primary", "test_primary", "Terra test, synthetic gaps"),
         ("test_aquab6_frozencal", "test_aquab6", "Terra + real Aqua dead pattern, frozen PRIMARY cal"),
         ("test_aquab6_b6cal", "test_aquab6", "same, calibrated on the real pattern"),
         ("test_aquaprodb6", "test_aquaprodb6", "genuine Aqua, b6 gaps on working detectors (Aqua cal)"),
         ("test_aquapseudo", "test_aquapseudo", "**genuine Aqua, pseudo-dead b6 (defect-derived pseudo-gap geometry; pseudo-dead cal)**"),
         ("test_aquaprod", "test_aquaprod", "genuine Aqua, b6+b7 gaps (secondary)"),
         ("geo_aquapseudo", "geo_aquapseudo", "S. America, genuine Aqua pseudo-dead b6"),
         ("geo_aquaprodb6", "geo_aquaprodb6", "S. America, genuine Aqua b6 gaps")]
H("T2 MODIS Aqua band 6 — reliability (Δ = relative MAE@80 improvement of evid_rm over the comparator, 95% CI over whole MODIS tiles; "
  "pixel-90 coverage and interval score ×10⁻³ at the stated calibrator: 50-draw mean, group-equal, where the calibration-detail run exists; † = analyze.py single calibration draw)",
  ["model", "condition", "U-Net / local PCA MAE", "Δ vs feat", "Δ vs feat_tta (similar cost)", "Δ vs evid (spectral only)",
   "Δ vs evid_rm_nofeat", "Δ vs rm", "Δ vs raw local var / raw disagreement (untrained)", "cov feat / feat_tta / evid_rm",
   "IS feat / feat_tta / evid_rm", "block cov feat / evid_rm"])
for m, mlab in MODELS:
    for rtag, ttag, clab in MCOND:
        r = j(f"ev3_{m}/report_{rtag}.json")
        if r is None:
            if m == "aq" and ("primary" in rtag or "aquab6" in rtag):
                continue
            row(mlab, clab, "pending", "", "", "", "", "", "", "", "", "")
            continue
        tb = j(f"ev3_{m}/tileboot_{ttag}.json")
        t = tb["tile"] if tb else {}
        c = r["conformal"]
        cal = rtag.split("_", 1)[1] if rtag.startswith(("test_aquapro", "test_aquapse")) else None
        cd = j(f"ev3_{m}/confdetail_{ttag}_calcal_{cal}.json") if cal else None
        if cd:  # 50-draw mean, group-equal coverage / entry interval score
            g = lambda h, k="coverage": (cd["heads"][h]["draws"]["cov_ge" if k == "coverage" else "is_entry"]["mean"]
                                         if h in cd["heads"] else float("nan"))
            dag = ""
        else:  # analyze.py: one calibration draw (single-draw variability, see T2e)
            g = lambda h, k="coverage": c[h]["pixel_90"][k] if h in c else float("nan")
            dag = "†"
        row(mlab, clab, f"{f3(r['point']['xhat']['mae'])} / {f3(r['point']['local']['mae'])}",
            *[ci(t.get(f"rel_mae80_{x}")) for x in ("feat", "feat_tta", "evid", "evid_rm_nofeat", "rm")],
            f"{ci(t.get('rel_mae80_raw_var'))} / {ci(t.get('rel_mae80_raw_dis'))}" if "rel_mae80_raw_var" in t else "—",
            f"{g('feat'):.3f} / {g('feat_tta'):.3f} / {g('evid_rm'):.3f}{dag}",
            f"{f3(g('feat', 'interval_score'), d=1)} / {f3(g('feat_tta', 'interval_score'), d=1)} / {f3(g('evid_rm', 'interval_score'), d=1)}{dag}",
            (f"{cd['heads']['feat']['draws']['cov_blk_ge']['mean']:.3f} / {cd['heads']['evid_rm']['draws']['cov_blk_ge']['mean']:.3f}"
             if cd else f"{c['feat']['block_90']['coverage']:.3f} / {c['evid_rm']['block_90']['coverage']:.3f}†"))

H("T2b Pseudo-dead (working-detector) vs genuinely dead targets, genuine Aqua b6 (test; `modis_deadcheck.py`)",
  ["model", "depth 1 / 2 / 3–4 / 5–8 / 9–16 / >16 px: pseudo", "same: dead", "KS: s_feat / s_feat_tta / s_evid_rm",
   "pseudo cov (deployed cal) feat / feat_tta / evid_rm", "re-weighted to dead (depth×scale)", "re-weighted (depth×view zenith)",
   "pseudo cov ideal / noisy detectors (evid_rm)"])
for m, mlab in MODELS:
    r = j(f"ev3_{m}/deadcheck_test.json")
    if r is None:
        row(mlab, "pending", "", "", "", "", "", "")
        continue
    ds = r["depth_share"]
    cv = r["coverage"]
    hs = [h for h in ("feat", "feat_tta", "evid_rm") if h in cv]
    rw = lambda k: " / ".join(f"{cv[h]['deployed'][k]['cov']:.3f}" if k in cv[h]["deployed"] else "—" for h in hs)
    qc = cv["evid_rm"]["deployed"]["by_qc"]
    row(mlab, " / ".join(f"{v['pseudo']:.3f}" for v in ds.values()), " / ".join(f"{v['dead']:.3f}" for v in ds.values()),
        " / ".join(f"{r['distributions'].get('s_' + h, {}).get('ks', float('nan')):.3f}" for h in hs),
        " / ".join(f"{cv[h]['deployed']['cov']:.3f}" for h in hs), rw("reweighted_depth_x_scale"), rw("reweighted_depth_x_vzen"),
        f"{qc.get('0', {}).get('cov', float('nan')):.3f} / {qc.get('7', {}).get('cov', float('nan')):.3f}")

H("T2b' Re-weighting diagnostics and sensitivity (evid_rm, deployed calibrator, depth × scale-decile strata; test)",
  ["model", "donor: same location (other period) / same tile / any", "dead mass without pseudo support", "min pseudo n in dead strata",
   "max weight / ESS fraction", "pseudo cov [tile 95%]", "re-weighted cov [tile 95%]", "re-weighted cov if dead errors ×1.1 / ×1.2 / ×1.3",
   "inflation k at re-weighted cov 0.85 / 0.80"])
for m, mlab in MODELS:
    r = j(f"ev3_{m}/deadcheck_test.json")
    if r is None or "donor_provenance" not in r:
        row(mlab, "pending", "", "", "", "", "", "", "")
        continue
    dp, h = r["donor_provenance"], r["coverage"]["evid_rm"]
    rd, tb, inf = h["reweight_diagnostics"], h["tile_bootstrap"], h["inflation_sensitivity"]
    row(mlab, f"{dp['same_location_other_period']:.3f} / {dp['same_tile']:.3f} / {dp['any_chip']:.3f}",
        f"{rd['dead_mass_without_support']:.4f}", rd["min_pseudo_n_in_dead_strata"], f"{rd['max_weight']:.1f} / {rd['ess_fraction']:.2f}",
        f"{h['deployed']['cov']:.3f} [{tb['pseudo']['p025']:.3f}, {tb['pseudo']['p975']:.3f}]",
        f"{h['deployed']['reweighted_depth_x_scale']['cov']:.3f} [{tb['reweighted']['p025']:.3f}, {tb['reweighted']['p975']:.3f}]",
        " / ".join(f"{inf['reweighted_cov_by_k'][k]:.3f}" for k in ("1.1", "1.2", "1.3")),
        f"{inf['k_at_cov']['0.85']:.2f} / {inf['k_at_cov']['0.8']:.2f}")

H("T2f Transport simulation on intact Terra b6 (both constructions observable; `--terra_pseudo` vs real dead-pattern dumps; "
  "calibrated on the pseudo construction; entry-pooled coverage; deployed calibrator (draw 0); paired whole-tile 95% intervals; "
  "the last-but-one column summarizes estimate − actual over the 50 calibration draws)",
  ["model", "head", "pseudo cov", "re-weighted estimate for dead targets", "ACTUAL dead-target cov [tile 95%]",
   "estimate − actual [paired tile 95%]", "pseudo − actual [paired tile 95%]", "depth-1 targets: pseudo / actual cov",
   "actual cov with dead-construction calibrator", "estimate − actual over cal draws: mean [5–95%]", "MAE pseudo / dead ×10⁻³"])
T2F_NOTES = []
for m, mlab in (("mod_b6", "pmod_b6 + fh3_mod_b6"), ("aq", "pmod_aq + fh3_aq")):
    r = j(f"ev3_{m}/deadcheck_test_tsim.json")
    if r is None:
        row(mlab, "pending", "", "", "", "", "", "", "", "", "")
        continue
    for h in ("feat", "feat_tta", "evid_rm"):
        if h not in r["coverage"]:
            continue
        x = r["coverage"][h]
        act, tb = x["dead_actual"], x["tile_bootstrap"]
        row(mlab, h, f"{x['deployed']['cov']:.3f}", f"{x['deployed']['reweighted_depth_x_scale']['cov']:.3f}",
            f"{act['deployed']['cov']:.3f} [{tb['dead_actual']['p025']:.3f}, {tb['dead_actual']['p975']:.3f}]",
            f"{act['reweighted_estimate_minus_actual']:+.3f}" + (f" [{tb['reweighted_minus_actual']['p025']:+.3f}, "
                                                                 f"{tb['reweighted_minus_actual']['p975']:+.3f}]" if "reweighted_minus_actual" in tb else ""),
            f"{act['pseudo_minus_actual']:+.3f}" + (f" [{tb['pseudo_minus_actual']['p025']:+.3f}, {tb['pseudo_minus_actual']['p975']:+.3f}]"
                                                    if "pseudo_minus_actual" in tb else ""),
            f"{x['deployed']['by_depth']['1']['cov']:.3f} / {act['by_depth']['1']:.3f}",
            f"{act['dead_calibrated']['cov_deployed']:.3f}" if "dead_calibrated" in act else "—",
            (lambda e: f"{e['mean']:+.3f} [{e['p05']:+.3f}, {e['p95']:+.3f}]" if e else "—")(act.get("estimate_minus_actual_over_cal_draws")),
            f"{f3(x['deployed']['mae'])} / {f3(act['deployed']['mae'])}")
    ub = [r["coverage"][h]["tile_bootstrap"].get("unsupported_dead_mass") for h in ("feat", "feat_tta", "evid_rm") if h in r["coverage"]]
    if all(ub):
        T2F_NOTES.append(f"\n{mlab}: tile draws with dead mass in strata lacking pseudo support (dropped, rest renormalized): "
                 + "; ".join(f"{h} {100 * u['share_of_draws_gt0']:.0f}% of draws (max {100 * u['max']:.1f}% of dead mass)"
                             for h, u in zip(("feat", "feat_tta", "evid_rm"), ub)) + f"; {r['coverage']['evid_rm']['tile_bootstrap'].get('n_draws', '?')} draws.\n")

L.extend(T2F_NOTES)

fp = j("ev3_aq/fill_provenance.json")
H("T2c Defect provenance (MYD09A1, cal/test/geo chips; `modis_fill_provenance.py`)", ["quantity", "value"])
if fp:
    row("chips / valid pixels", f"{fp['n_chips']} / {fp['n_valid_pixels']:,}")
    row("b6 fill share of valid pixels (other Aqua bands valid)", f"{fp['fill_share_of_valid']:.4f}")
    row("fill pixels flagged 'dead detector' (QC 1000)", f"{fp['share_fill_flagged_dead']:.7f}")
    row("working b6 pixels: ideal (0000) / noisy detector (0111)", f"{fp['share_working_ideal']:.3f} / {fp['share_working_flagged_noisy']:.3f}")
    row("fill share in other Aqua bands; Terra b6 fill", f"{max(fp['other_aqua_band_fill_share'].values()):.1e}; {fp['terra_b6_fill_share']:.1e}")
    row("P(fill | left neighbour fill) / P(fill | upper neighbour fill)", f"{fp['p_fill_given_left_fill']:.3f} / {fp['p_fill_given_up_fill']:.3f}")
    row("median view zenith, dead vs working (deg)", " / ".join(f"{x:.2f}" for x in fp["vzen_median_dead_vs_working_deg"]))
else:
    row("pending", "")

H("T2d Cross-satellite descriptive check: Aqua b6 vs Terra b6, same 8-day period (×10⁻³, location-equal means)",
  ["model / split", "observed Aqua (working) vs Terra", "ideal / noisy detectors", "reconstructed Aqua (dead) vs Terra",
   "ratio", "chip-level Spearman"])
for m, mlab in MODELS:
    for s in ("test", "geo"):
        r = j(f"ev3_{m}/crosscheck_{s}.json")
        if r is None:
            row(f"{mlab} / {s}", "pending", "", "", "", "")
            continue
        row(f"{mlab} / {s}", f3(r["obs_vs_terra_b6"]), f"{f3(r.get('obs_vs_terra_b6_ideal'))} / {f3(r.get('obs_vs_terra_b6_noisy'))}",
            f3(r["recon_vs_terra_b6_dead"]), f"{r['ratio_recon_to_obs_floor']:.2f}", f"{r['spearman_chip_floor_vs_recon']:.3f}")

H("T2e MODIS calibration units (genuine Aqua; pixel-90; mean [5–95%] over 50 draws). group = one unit per location; tile = one unit per "
  "whole MODIS tile; +boot = calibration units resampled per draw",
  ["model", "condition", "units", "n cal units / quantile rank", "head", "cov ge", "cov tile-equal", "width (×10⁻³)"])
for m, mlab in MODELS:
    for k in ("aquapseudo", "aquaprodb6"):
        for sfx, ulab in (("", "group"), ("_calboot", "group+boot"), ("_cutile", "tile"), ("_cutile_calboot", "tile+boot")):
            r = j(f"ev3_{m}/confdetail_test_{k}_calcal_{k}{sfx}.json")
            if r is None:
                continue
            for h in ("feat", "feat_tta", "evid_rm"):
                if h not in r["heads"]:
                    continue
                d = r["heads"][h]["draws"]
                row(mlab, k, ulab, f"{r['meta'].get('n_cal_units', r['meta']['n_cal_groups'])} / {r['meta'].get('quantile_rank', '—')}", h,
                    f"{d['cov_ge']['mean']:.3f} [{d['cov_ge']['p05']:.3f}, {d['cov_ge']['p95']:.3f}]",
                    f"{d['cov_ce']['mean']:.3f}" if "cov_ce" in d else "—", f3(d["width_entry"]["mean"], d=1))

# ======================================================================= 3. S2 ranking
SC = ["const", "geom", "ens", "geom_tex", "rm", "feat", "feat_wide", "tta", "feat_ens", "feat_rm", "evid", "evid_rm_nofeat", "dis",
      "feat_tta", "evid_rm", "evid_rm_ens"]
S2C = [("test_primary", "test"), ("geo_primary", "S. America"), ("test_stress", "test, wider gaps"), ("test_block2d", "2-D blocks (abstain F1)")]
H("T3 Sentinel-2 reliability ranking: MAE@80 (×10⁻³) and Δ = (other − evid_rm)/other, % [95% group-bootstrap CI]; all arms from ONE dump per condition",
  ["score"] + [lab for _, lab in S2C])
reps = {t: j(f"ev3/report_{t}.json") for t, _ in S2C}
for s in SC:
    cells = []
    for t, _ in S2C:
        r = reps[t]
        if r is None or s not in r["selective"]:
            cells.append("pending" if r is None else "—")
            continue
        m80 = r["selective"][s]["mae@80"]
        cells.append(f"**{f3(m80, d=3)}**" if s == "evid_rm" else f"{f3(m80, d=3)} ({ci(r['paired'].get(f'rel_mae80_{s}'))})")
    row(s, *cells)

H("T3b Robustness of the in-distribution effect (relative AURC₀.₅ / MAE@80 improvement of evid_rm, %, 95% CI)",
  ["check", "vs feat", "vs feat_tta"])
sb = j("ev3/spatialboot_test_primary_evid_rm.json")
if sb:
    for sch, lab in (("group", "group bootstrap"), ("macro2deg", "2° macro-cell bootstrap"), ("block10deg", "10° block bootstrap")):
        s_ = sb["schemes"][sch]
        row(f"AURC₀.₅, {lab} ({s_['n_clusters']} clusters)", ci(s_.get("rel_aurc_feat")), ci(s_.get("rel_aurc_feat_tta")))
    lo = sb["leave_one_continent_out"]
    row("leave-one-continent-out AURC₀.₅ (min … max)", f"{100 * min(v['rel_aurc_feat'] for v in lo.values()):+.1f} … {100 * max(v['rel_aurc_feat'] for v in lo.values()):+.1f}",
        f"{100 * min(v['rel_aurc_feat_tta'] for v in lo.values()):+.1f} … {100 * max(v['rel_aurc_feat_tta'] for v in lo.values()):+.1f}" if "rel_aurc_feat_tta" in next(iter(lo.values())) else "—")
    for col in ("CONTINENT", "biome"):
        het = sb["heterogeneity"][col]
        pos = sum(1 for v in het.values() if v["rel_aurc_feat"]["lo"] > 0)
        row(f"{col.lower()} strata (≥ 8 groups): CI > 0 / total; range of AURC₀.₅ effect", f"{pos}/{len(het)}; "
            f"{100 * min(v['rel_aurc_feat']['est'] for v in het.values()):+.1f} … {100 * max(v['rel_aurc_feat']['est'] for v in het.values()):+.1f}", "")
for run, lab in (("ev3_s1", "seed 1 U-Net + heads"), ("ev3_s2", "seed 2 U-Net + heads"), ("ev3_small", "2.5 M U-Net"),
                 ("ev3_rep1", "heads retrained, seed 1 (same U-Net)"), ("ev3_rep2", "heads retrained, seed 2 (same U-Net)"),
                 ("ev3_l7", "Landsat-7"), ("ev3_mod", "MODIS Terra (pmod_s0)")):
    r = j(f"{run}/report_test_primary.json")
    row(f"MAE@80, {lab}", ci(r["paired"].get("rel_mae80_feat")) if r else "pending",
        ci(r["paired"].get("rel_mae80_feat_tta")) if r and "rel_mae80_feat_tta" in r["paired"] else "—")
for t, lab in S2C:
    for comp in ("feat", "feat_tta"):
        e = j(f"ev3/effect_{t}_evid_rm_vs_{comp}.json")
        if e:
            row(f"extra retained pixels at {comp}'s MAE@80 budget, {lab} (pp)", f"{e['ret_gain_pp']['est']:+.2f} [{e['ret_gain_pp']['lo']:.2f}, {e['ret_gain_pp']['hi']:.2f}]",
                f"abs. MAE@80 diff {f3(e['abs_diff']['est'], s=1e4, d=2)}×10⁻⁴")

# ======================================================================= 4. calibration
CC = [("ev3", "test_primary", "cal_primary", "test (exchangeable)"), ("ev3", "geo_primary", "cal_primary", "S. America (shift)"),
      ("ev3", "test_stress", "cal_primary", "test, wider gaps (shift)"), ("ev3", "geo_stress", "cal_primary", "S. America, wider gaps (shift)"),
      ("ev3", "test_block2d", "cal_primary", "2-D blocks (shift)"), ("ev3", "test_stripes_w32", "cal_primary", "640 m stripes (shift)"),
      ("ev3", "test_stripes_w64", "cal_primary", "1280 m stripes (shift)"),
      ("ev3_broad", "test_broad_calcal_broad_abst", None, "Tier A test BROAD (exchangeable)"),
      ("ev3_broad", "test_block2d_calcal_broad_abst", None, "Tier A 2-D blocks (shift)"),
      ("ev3_broad2", "test_broad_calcal_broad_abst", None, "Tier B test BROAD (exchangeable)"),
      ("ev3_broad2", "test_block2d_calcal_broad_abst", None, "Tier B 2-D blocks (shift)"),
      ("ev3_l7", "test_primary", "cal_primary", "Landsat-7 test"), ("ev3_l7", "test_slc", "cal_primary", "Landsat-7 real SLC geometry, frozen cal"),
      ("ev3_rep1", "test_primary", "cal_primary", "test, heads retrained seed 1"), ("ev3_rep2", "test_primary", "cal_primary", "test, heads retrained seed 2"),
      ("ev3_rep1", "test_stress", "cal_primary", "wider gaps, heads retrained seed 1"), ("ev3_rep2", "test_stress", "cal_primary", "wider gaps, heads retrained seed 2")]
H("T4 Conformal calibration (pixel-90 unless stated; 50 calibration draws, CONDITIONAL on the fixed calibration set; ge = group-equal estimand; "
  "the last column is an ORACLE diagnostic: scale rescaled on the test set to exactly 90% coverage)",
  ["condition", "head", "cov ge mean [5–95%]", "entry", "block-90 ge", "B11 / B12", "groups < 0.8 (%)", "5th-pct group cov",
   "width entry (×10⁻³)", "IS entry", "oracle matched-90 width / IS (entry)"])
for run, t, cal, lab in CC:
    fn = f"{run}/confdetail_{t}_cal{cal}.json" if cal else f"{run}/confdetail_{t}.json"
    r = j(fn)
    if r is None:
        row(lab, "pending", *[""] * 9)
        continue
    for h in ("geom", "feat", "feat_tta", "feat_rm", "evid", "evid_rm"):
        if h not in r["heads"]:
            continue
        d, m = r["heads"][h]["draws"], r["heads"][h]["matched"]["entry"]
        row(lab, h, f"{d['cov_ge']['mean']:.3f} [{d['cov_ge']['p05']:.3f}, {d['cov_ge']['p95']:.3f}]", f"{d['cov_entry']['mean']:.3f}",
            f"{d['cov_blk_ge']['mean']:.3f}", f"{d['cov_ge_B11']['mean']:.3f} / {d['cov_ge_B12']['mean']:.3f}",
            f"{100 * d['grp_lt80']['mean']:.3f}", f"{d['grp_p05']['mean']:.3f}", f3(d["width_entry"]["mean"], d=1),
            f3(d["is_entry"]["mean"], d=1), f"{f3(m['width_entry'], d=1)} / {f3(m['is_entry'], d=1)}")

H("T4b Calibration-unit sensitivity, Sentinel-2 (pixel-90; group = one unit per location group; macro = one unit per 2° macro-cell "
  "(split unit); +boot = calibration units resampled per draw, i.e. variability over calibration geographies)",
  ["condition", "units", "n cal units / quantile rank", "head", "cov ge mean [5–95%]", "cov macro-cell-equal", "width entry (×10⁻³)"])
for t, lab in (("test_primary", "test"), ("geo_primary", "S. America"), ("test_stress", "wider gaps"), ("test_block2d", "2-D blocks")):
    for sfx, ulab in (("", "group"), ("_calboot", "group+boot"), ("_cumacro2deg", "macro"), ("_cumacro2deg_calboot", "macro+boot")):
        r = j(f"ev3/confdetail_{t}_calcal_primary{sfx}.json")
        if r is None:
            continue
        for h in ("feat", "feat_tta", "evid_rm"):
            d = r["heads"][h]["draws"]
            row(lab, ulab, f"{r['meta'].get('n_cal_units', r['meta']['n_cal_groups'])} / {r['meta'].get('quantile_rank', '—')}", h,
                f"{d['cov_ge']['mean']:.3f} [{d['cov_ge']['p05']:.3f}, {d['cov_ge']['p95']:.3f}]",
                f"{d['cov_ce']['mean']:.3f}" if "cov_ce" in d else "—", f3(d["width_entry"]["mean"], d=1))

H("T4c Conditional coverage spread (group-equal within stratum, 50-draw mean; strata with ≥ 8 groups): min–max",
  ["condition", "stratum", "feat", "feat_tta", "evid_rm"])
for run, t, cal, lab in CC[:7]:
    r = j(f"{run}/confdetail_{t}_cal{cal}.json")
    if r is None:
        continue
    for s in ("biome", "continent", "surface", "gap_width_px", "dist_to_observed_px", "band"):
        cells = []
        for h in ("feat", "feat_tta", "evid_rm"):
            st = r["heads"].get(h, {}).get("strata", {}).get(s, {})
            v = [x["cov_ge"] for x in st.values() if x["n_groups"] >= 8 and x["cov_ge"] == x["cov_ge"]]
            cells.append(f"{min(v):.3f}–{max(v):.3f}" if v else "—")
        row(lab, s, *cells)

# ======================================================================= 5. F2 + confirmatory family
H("T5 Fairness control F2 (BROAD-trained) — Δ MAE@80 of evid_rm (%, 95% CI; F1 abstention applied)",
  ["setting", "comparator", "test BROAD", "test PRIMARY", "S. America BROAD", "2-D blocks (unseen)"])
for run, lab in (("ev3_broad", "Tier A: BROAD heads, original U-Net"), ("ev3_broad2", "Tier B: BROAD U-Net + BROAD heads")):
    for comp in ("feat", "feat_tta"):
        cells = []
        for t in ("test_broad", "test_primary", "geo_broad", "test_block2d"):
            r = j(f"{run}/report_{t}.json")
            cells.append(ci(r["paired"].get(f"rel_mae80_{comp}")) if r else "pending")
        row(lab, comp, *cells)

H("T5b Confirmatory family (protocol §1.4b/§1.4e): one-sided Wald tests with spatial-cluster (2° macro-cell) bootstrap SE; Holm",
  ["hypothesis", "estimate", "cluster-bootstrap 95% CI", "SE", "z", "p (one-sided)", "Holm-adjusted p", "decision (α = 0.05)"])
fam = []
if sb:
    q = sb["schemes"]["macro2deg"]["rel_aurc_feat"]
    fam.append(("H1: AURC₀.₅ evid_rm better than feat (test PRIMARY)", q["est"], q["lo"], q["hi"], q.get("se")))
for tag, lab in (("geo_primary", "H1-shift (a): gap grows under geographic shift (S. America)"),
                 ("test_stress", "H1-shift (b): gap grows under severity shift (wider gaps)")):
    r = j(f"ev3/did_test_primary_vs_{tag}_evid_rm_vs_feat.json")
    if r and "cluster_bootstrap" in r:
        c = r["cluster_bootstrap"]["rel80"]
        fam.append((lab + " [DiD of rel. MAE@80, pp]", c["did"], c["ci"][0], c["ci"][1], c["se"]))
if fam:
    ps = [0.5 * math.erfc(e / s / math.sqrt(2)) if s else float("nan") for _, e, _, _, s in fam]  # upper tail, no cancellation
    fp_ = lambda v: "< 1e-15" if v < 1e-15 else f"{v:.1e}"  # normal-tail values beyond this are not meaningful
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run_max = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run_max
    for (lab, e, lo, hi, s), p, pa in zip(fam, ps, adj):
        row(lab, f"{100 * e:+.2f}" + ("%" if lab.startswith("H1:") else " pp"), f"[{100 * lo:.2f}, {100 * hi:.2f}]", f"{100 * s:.2f}", f"{e / s:.1f}",
            fp_(p), fp_(pa), "reject H0" if pa < 0.05 else "not rejected")
else:
    row("pending", "", "", "", "", "", "", "")
for tag in ("geo_primary", "test_stress"):
    r = j(f"ev3/did_test_primary_vs_{tag}_evid_rm_vs_feat_tta.json")
    if r and "cluster_bootstrap" in r:
        c = r["cluster_bootstrap"]["rel80"]
        row(f"(exploratory) same DiD vs feat_tta, {tag}", f"{100 * c['did']:+.2f} pp", f"[{100 * c['ci'][0]:.2f}, {100 * c['ci'][1]:.2f}]", "", "", "", "", "")

# ======================================================================= 6. falsification / sweeps
sw = j("ev3/sweep.json")
H("T6 Fixed-geometry sweeps, evidence shuffle and guidance removal (test, frozen PRIMARY calibrator): pixel-90 coverage / MAE@80 (×10⁻³)",
  ["condition", "n entries", "U-Net MAE", "feat", "evid", "evid_rm"])
if sw:
    for s_ in sorted(sw, key=lambda r: r["tag"]):
        row(s_["tag"].replace("test_", ""), f"{s_['n']:,}", f3(s_["mae_xhat"]),
            *[f"{s_.get(f'px90cov_{h}', float('nan')):.3f} / {f3(s_.get(f'mae80_{h}'))}" for h in ("feat", "evid", "evid_rm")])
mc = j("ev3/minor_checks.json")
if mc:
    for k, v in mc["abstention_precision"].items():
        row(f"F1 abstention, {k}", f"rate {v['abstain_rate']:.3f}", f"MAE supported / abstained {f3(v['mae_supported'], d=1)} / {f3(v['mae_abstained'], d=1)}",
            f"cov feat sup/abst {fc(v['cov90_supported_feat'])}/{fc(v['cov90_abstained_feat'])}", "",
            f"cov evid_rm sup/abst {fc(v['cov90_supported_evid_rm'])}/{fc(v['cov90_abstained_evid_rm'])}")
wb = j("ev3/report_test_wholeband_abstain.json")
if wb:  # every entry unsupported: no supported population, so no interval summary is produced
    row("F1 abstention, test_wholeband", f"rate {wb['abstention']['entry_rate']:.3f}", "supported population empty",
        "— (none)", "", "— (none)")

# ======================================================================= 7. re-mask audit + cost
H("T7 Re-mask audit: representativeness and offset sensitivity (640 test chips)", ["spec", "offset set", "raw Spearman", "evid_rm rel. vs feat", "feat_rm rel. vs feat"])
for sp in ("primary", "stress"):
    r = j(f"ev3/remask_study_{sp}.json")
    if r is None:
        row(sp, "pending", "", "", "")
        continue
    for k, v in r["by_set"].items():
        row(sp, k, f"{v['spearman_raw']:.3f}", f"{100 * v['evid_rm_rel_vs_feat']:+.1f}%", f"{100 * v['feat_rm_rel_vs_feat']:+.1f}%")
    rp = r["representativeness"]
    row(sp, "depth share 1/2/3–4/5–8/9–16 (true | pseudo)", " / ".join(f"{x:.3f}" for x in rp["true"]["share_by_depth"][:5]),
        " / ".join(f"{x:.3f}" for x in rp["pseudo"]["share_by_depth"][:5]), "")
    row(sp, "MAE by depth ×10⁻³ (true | pseudo)", " / ".join(f3(x) for x in rp["true"]["mae_by_depth"][:5]),
        " / ".join(f3(x) for x in rp["pseudo"]["mae_by_depth"][:5]), "")
H("T7b Inference cost on the shared H100 (ms per 256×256 chip, 128×128 scored; repeated runs at different times on a GPU shared "
  "with other users, utilization recorded at the end; the fastest observed run is the best available estimate)",
  ["run", "time", "U-Net", "feat", "feat_tta", "evid", "feat_rm", "evid_rm", "stages: local evidence / re-mask / TTA",
   "evid_rm s / output Mpx", "evid_rm / feat", "feat_tta / feat", "GPU util at end"])
TRUNS = sorted(os.path.basename(f)[7:-5] for f in glob.glob(f"{R}/ev3/timing_r*.json") if not f.endswith(".prov.json"))
for k in TRUNS:
    t = j(f"ev3/timing_{k}.json")
    if t is None:
        row(k, "pending", *[""] * 11)
        continue
    mm, st_ = t["method_ms_per_chip"], t["ms_per_chip"]
    row(k, t.get("time", ""), f"{st_['unet']:.1f}", *[f"{mm[x]:.1f}" for x in ("feat", "feat_tta", "evid", "feat_rm", "evid_rm")],
        f"{st_['local']:.1f} / {st_['remask']:.1f} / {st_['tta']:.1f}", f"{t['method_s_per_output_mpx']['evid_rm']:.2f}",
        f"{t['overhead_vs_feat']['evid_rm']:.2f}×", f"{t['overhead_vs_feat']['feat_tta']:.2f}×", "; ".join(t.get("gpu_util_at_end", [])))

# ======================================================================= 8. decisions (exploratory)
DC = [("ev3", "test_primary", "test"), ("ev3", "geo_primary", "S. America"), ("ev3", "test_stress", "wider gaps"),
      ("ev3", "test_block2d", "2-D blocks"), ("ev3", "test_stripes_w32", "640 m stripes"),
      ("ev3_broad", "test_broad", "Tier A test BROAD"), ("ev3_broad", "test_block2d", "Tier A 2-D blocks"),
      ("ev3_broad2", "test_broad", "Tier B test BROAD"), ("ev3_broad2", "test_block2d", "Tier B 2-D blocks")]
H("T8 Index-threshold decisions — selective ranking at a fixed decided fraction (EXPLORATORY). Errors per million decided entries; "
  "standardized margin |ĝ−t|/σ_g per head vs the literal margin |ĝ−t|; prediction-only eligibility; NDMI and NBR at t = 0.1 (all t in JSON)",
  ["condition", "index", "decided", "base rate (all) /10⁶", "margin", "const (Jacobian)", "feat", "feat_tta", "evid_rm",
   "evid_rm vs feat: fewer /10⁶ [macro-cell CI]", "evid_rm vs feat_tta: fewer /10⁶ [CI]"])
for run, t, lab in DC:
    r = j(f"{run}/decision2_{t}.json")
    if r is None:
        row(lab, "pending", *[""] * 9)
        continue
    cn = r["meta"]["cluster"]
    for ix, p in [(ix, p) for ix in ("ndmi", "nbr") for p in (80, 90, 95)]:
        s_ = r["selective"].get(f"{ix}@0.1")
        e = lambda h: f"{1e6 * s_[f'{h}_err@{p}']:.0f}" if f"{h}_err@{p}" in s_ else "—"
        cmp = lambda h: (f"{s_[f'evid_rm_vs_{h}@{p}']['abs_per_million']:+.0f} [{s_[f'evid_rm_vs_{h}@{p}'][f'abs_ci_{cn}'][0]:.0f}, "
                         f"{s_[f'evid_rm_vs_{h}@{p}'][f'abs_ci_{cn}'][1]:.0f}]") if f"evid_rm_vs_{h}@{p}" in s_ else "—"
        row(lab, ix.upper(), f"{p}%", f"{s_['base_errors_per_million']:.0f}", e("margin"), e("const"), e("feat"), e("feat_tta"), e("evid_rm"), cmp("feat"), cmp("feat_tta"))
H("T8b Deployed interval-exclusion rule (ONE calibration draw, α = 0.1 index interval; t = 0.1): decided fraction, "
  "error among decided (/10⁶), index-interval coverage; [5–95%] over 50 calibration draws (conditional on the calibration set). "
  "Calibrated per index (NDMI on B11 entries, NBR on B12 entries); macro-cell units use the hierarchical macro-cell → group → entry sampler",
  ["condition", "index", "cal units", "head", "decided", "error among decided /10⁶", "errors per 10⁶ eligible",
   "coverage entry / ge / ce (ce = cluster-equal, the population matching cluster units)"])
for run, t, lab in DC:
    r = j(f"{run}/decision2_{t}.json")
    if r is None:
        continue
    for (unit, ru), ix, h in [(u, ix, h) for u in r["rule"].items() for ix in ("ndmi", "nbr") for h in ("feat", "feat_tta", "evid_rm")]:
        v = ru.get(f"{ix}|{h}")
        if v is None:
            continue
        dp, sp = v["deployed"], v["p05_p95_over_cal_draws"]
        row(lab, ix.upper(), f"{unit.split('=')[1]} (n={ru.get(f'{ix}|n_cal_units', ru.get('n_cal_units'))})", h,
            f"{dp['decided@0.1']:.3f} [{sp['decided@0.1'][0]:.3f}, {sp['decided@0.1'][1]:.3f}]",
            f"{1e6 * dp['err_among_decided@0.1']:.0f} [{1e6 * sp['err_among_decided@0.1'][0]:.0f}, {1e6 * sp['err_among_decided@0.1'][1]:.0f}]",
            f"{dp['errors_per_million_eligible@0.1']:.0f}",
            f"{dp['cov']:.3f} / {dp['cov_ge']:.3f} / " + (f"{dp['cov_ce']:.3f}" if "cov_ce" in dp else "—"))

# ======================================================================= 9. region-mean estimators and intervals
H("T9 Region-mean index estimators (128×128 regions; mean |error| ×10⁻⁴, group-equal; NDMI / NBR). Selective rows are labelled by the "
  "CAL threshold's nominal retention (80/95%); the realized test acceptance is given in parentheses",
  ["estimator", "test (narrow gaps)", "wider gaps", "640 m stripes", "2-D blocks"])
ds = {t: j(f"ev3/downstream2_{t}.json") for t in ("test_primary", "test_stress", "test_stripes_w32", "test_block2d")}
EST = ["cc", "ps", "greg", "rec", "sel_feat_80", "sel_evid_rm_80", "selps_feat_80", "selps_evid_rm_80", "selps_evid_rm_95"]
for est in EST:
    cells = []
    for t, r in ds.items():
        if r is None:
            cells.append("pending")
            continue
        v = [r["result"][ix]["estimators"].get(est) for ix in ("ndmi", "nbr")]
        cells.append(" / ".join((f"{1e4 * x['mae']:.2f}" + (f" (acc. {100 * x['accept_frac']:.0f}%)" if "accept_frac" in x else ""))
                                if x and "mae" in x else "—" for x in v))
    row(est, *cells)
H("T9b Region-level intervals for the reconstruct-all area mean (NDMI; group-equal coverage over 50 draws; width ×10⁻⁴; "
  "_ind = pixel scales aggregated as independent, otherwise as fully correlated; matched-90 width is an oracle diagnostic)",
  ["condition", "scale", "coverage ge", "width", "matched-90 width"])
for t in ("test_primary", "geo_primary", "test_stress", "test_block2d", "test_stripes_w32"):
    r = j(f"ev3/decision_region_{t}.json")
    if r is None:
        continue
    for h, v in r["regions"]["ndmi"].items():
        if isinstance(v, dict) and h in ("const", "const_ind", "geom", "geom_ind", "feat", "feat_ind", "feat_rm", "feat_rm_ind",
                                         "evid_rm", "evid_rm_ind"):
            row(t, h, f"{v['cov_ge']:.3f}", f"{1e4 * v['width']:.2f}", f"{1e4 * v['matched90_width']:.2f}")

# ======================================================================= 10. code checks
H("T10 Binned bootstrap approximation vs exact on identical draws (200 draws; max |binned − exact| over draws)",
  ["dump", "scheme", "statistic", "exact point [95% CI]", "K=1000", "K=2000", "K=4000", "K=8000"])
for t in ("test_primary", "test_stress"):
    r = j(f"ev3/binnedval_{t}.json")
    if r is None:
        row(t, "pending", *[""] * 6)
        continue
    for sch, v in r["schemes"].items():
        for k, o in v.items():
            row(t, sch, k, f"{o['exact_point']:.6f} [{o['exact_ci'][0]:.6f}, {o['exact_ci'][1]:.6f}]",
                *[f"{o[f'K{K}']['max_abs_diff']:.1e}" for K in (1000, 2000, 4000, 8000)])
H("T10b End-to-end leakage tests (every unavailable SWIR value replaced by noise; max |Δ| over all outputs)", ["models / mode", "chips", "perturbed values", "max |Δ| (pred, evidence, audit, texture, TTA, scales)", "projection: max change of available SWIR", "result"])
for f in sorted(f for f in glob.glob(f"{R}/fh3_*/integrity_*.json") if not f.endswith(".prov.json")):
    r = json.load(open(f))
    mx = max(r.get(k, 0.0) for k in ("max_diff_pred", "max_diff_evid", "max_diff_remask", "max_diff_tex", "max_diff_tta", "max_diff_scale"))
    row(f"{os.path.basename(os.path.dirname(f))} / {r.get('sensor', 's2')} {r.get('real_mask') or 'primary'}", r.get("n_chips", "—"),
        f"{r.get('n_perturbed', 0):,}", f"{mx:.1e}", f"{r['max_abs_change_available']:.1e}", "PASS" if r.get("PASS") else "FAIL")

# ======================================================================= 11. practical value: cost / ranking / coverage
TIM = min((j(f"ev3/timing_{k}.json") for k in TRUNS), key=lambda t: t["method_ms_per_chip"]["evid_rm"], default=None)  # fastest observed run
COST = {}
if TIM:
    mm, st_ = TIM["method_ms_per_chip"], TIM["ms_per_chip"]
    COST = dict(feat=mm["feat"], feat_tta=mm["feat_tta"], evid=mm["evid"], feat_rm=mm["feat_rm"], evid_rm=mm["evid_rm"],
                rm=st_["unet"] + st_["geom"] + st_["remask"] + st_["head_feat_rm"],
                raw_dis=st_["unet"] + st_["local"], raw_var=st_["unet"] + st_["local"], raw_audit=st_["unet"] + st_["local"],
                raw_rm=st_["unet"] + st_["remask"], raw_fit=st_["unet"] + st_["local"] + st_["remask"])
ARMS11 = [("feat", "learned features (baseline)"), ("feat_tta", "features + TTA spread (similar cost)"),
          ("evid", "features + spectral evidence"), ("feat_rm", "features + re-mask audit"), ("rm", "re-mask audit + geometry (trained)"),
          ("evid_rm", "full evidence (main)"), ("raw_dis", "UNTRAINED \\|local PCA − U-Net\\|"), ("raw_var", "UNTRAINED local-model SD"),
          ("raw_audit", "UNTRAINED local-model audit error"), ("raw_rm", "UNTRAINED raw re-mask error (65 px)"),
          ("raw_fit", "FITTED low-capacity mapping of the four raw scores (log-linear, dev split)")]
H("T11 Practical value: cost, ranking and calibrated coverage of trained heads and calibrated UNTRAINED scores (S2, frozen PRIMARY "
  "calibrator, one unit per group, 50-draw means; raw scores from ONE frozen specification fitted on the dev split (floors, fill "
  "values, fitted mapping; T11c) and used unchanged for calibration and ranking; `ev3_raw` dumps)",
  ["score", "ms / chip (fastest run; measured method totals, or derived = sum of measured components)",
   "MAE@80 Δ = (score − evid_rm)/score, %: test / wider / 2-D blocks (+ = evid_rm lower)",
   "pixel-90 cov: test / wider / 2-D blocks", "groups < 0.8 (wider gaps)", "IS at matched 90% ×10⁻³: test / wider / 2-D blocks (oracle)"])
T11C = (("test_primary", "test"), ("test_stress", "wider"), ("test_block2d", "blocks"))
sb11 = {t: j(f"ev3_raw/spatialboot_{t}_evid_rm.json") for t, _ in T11C}
cd11 = {t: j(f"ev3_raw/confdetail_{t}_calcal_primary.json") for t, _ in T11C}
for arm, lab in ARMS11:
    if not any(sb11.values()):
        row(lab, "pending", "", "", "", "")
        break
    rk = []
    for t, _ in T11C:
        g = (sb11[t] or {}).get("schemes", {}).get("group", {})
        rk.append("0 (ref.)" if arm == "evid_rm" else (ci(g.get(f"rel_mae80_{arm}")) if g.get(f"rel_mae80_{arm}") else "—"))
    cv, mt = [], []
    for t, _ in T11C:
        hh = (cd11[t] or {}).get("heads", {}).get(arm)
        cv.append(f"{hh['draws']['cov_ge']['mean']:.3f}" if hh else "—")
        mt.append(f3(hh["matched"]["entry"]["is_entry"], d=1) if hh else "—")
    hw = (cd11["test_stress"] or {}).get("heads", {}).get(arm)
    row(lab, (f"{COST[arm]:.1f}" + ("" if arm in ("feat", "feat_tta", "evid", "feat_rm", "evid_rm") else " (derived)")) if arm in COST else "—",
        " / ".join(rk), " / ".join(cv),
        f"{100 * hw['draws']['grp_lt80']['mean']:.1f}%" if hw else "—", " / ".join(mt))
H("T11b Same on MODIS (genuine Aqua, defect-derived pseudo-gaps on working b6 detectors, pseudo-dead calibrator; frozen dev-split "
  "raw specification; Δ with whole-tile 95% CI)",
  ["predictor", "score", "MAE@80 Δ vs evid_rm (%)", "pixel-90 cov", "IS ×10⁻³", "IS at matched 90% (oracle)"])
for m, mlab in MODELS:
    tb = j(f"ev3_{m}_raw/tileboot_test_aquapseudo.json")
    cd = j(f"ev3_{m}_raw/confdetail_test_aquapseudo_calcal_aquapseudo.json")
    if tb is None and cd is None:
        row(mlab, "pending", "", "", "", "")
        continue
    for arm, lab in ARMS11:
        q = (tb or {}).get("tile", {}).get(f"rel_mae80_{arm}")
        hh = (cd or {}).get("heads", {}).get(arm)
        if q is None and hh is None and arm != "evid_rm":
            continue
        row(mlab, lab, "0 (ref.)" if arm == "evid_rm" else ci(q), f"{hh['draws']['cov_ge']['mean']:.3f}" if hh else "—",
            f3(hh["draws"]["is_entry"]["mean"], d=1) if hh else "—", f3(hh["matched"]["entry"]["is_entry"], d=1) if hh else "—")
H("T11d REFERENCE ANALYSIS: cluster-unit calibration (S2 one unit per 2° macro-cell, MODIS one unit per tile; hierarchical "
  "cluster → group → entry sampler) and the matching CLUSTER-EQUAL pixel-90 coverage, mean [5–95%] over 50 draws conditional on "
  "the calibration set; interval score ENTRY-POOLED (×10⁻³), a different weighting from the coverage column",
  ["score", "S2 test", "S2 wider gaps", "S2 2-D blocks", "pmod_aq pseudo-gaps", "pmod_b6 pseudo-gaps", "pmod_s0 pseudo-gaps"])
cl11 = [j(f"ev3_raw/confdetail_{t}_calcal_primary_cumacro2deg.json") for t in ("test_primary", "test_stress", "test_block2d")] + \
       [j(f"ev3_{m}_raw/confdetail_test_aquapseudo_calcal_aquapseudo_cutile.json") for m in ("aq", "mod_b6", "mod")]
if any(cl11):
    for arm, lab in ARMS11:
        cells = []
        for r in cl11:
            hh = (r or {}).get("heads", {}).get(arm)
            if not hh or "cov_ce" not in hh["draws"]:
                cells.append("—" if r else "pending")
                continue
            c_ = hh["draws"]["cov_ce"]
            cells.append(f"{c_['mean']:.3f} [{c_['p05']:.3f}, {c_['p95']:.3f}]; IS {1e3 * hh['draws']['is_entry']['mean']:.1f}")
        row(lab, *cells)
    nu = [(r or {}).get("meta", {}) for r in cl11]
    L.append("\nCalibration units / quantile rank: " + "; ".join(f"{m_.get('n_cal_units', '?')} / {m_.get('quantile_rank', '?')}" for m_ in nu) + ".\n")
else:
    row("pending", "", "", "", "", "", "")
H("T11e Stronger simple alternative (§1.4h R5-1): gradient-boosted trees of the raw diagnostics + gap geometry + missingness "
  "flag (no network features, no neural head), fitted on the DEV split; Δ = (score − evid_rm)/score in MAE@80 (+ = evid_rm "
  "lower), 95% CI over groups (S2) or whole tiles (MODIS); pixel-90 coverage mean [5–95%] over 50 draws; IS entry-pooled ×10⁻³",
  ["condition", "R² log\\|error\\| (dev, entry-level hold-out)", "Δ raw_gbm vs evid_rm", "Δ feat vs raw_gbm",
   "group-unit cal: cov ge raw_gbm / evid_rm / feat", "cluster-unit cal: cov ce raw_gbm / evid_rm / feat", "IS raw_gbm / evid_rm / feat"])
for run, tag, lab in (("ev3_raw", "test_primary", "S2 test"), ("ev3_raw", "test_stress", "S2 wider gaps"),
                      ("ev3_raw", "test_block2d", "S2 2-D blocks"), ("ev3_aq_raw", "test_aquapseudo", "pmod_aq pseudo-gaps"),
                      ("ev3_mod_b6_raw", "test_aquapseudo", "pmod_b6 pseudo-gaps"), ("ev3_mod_raw", "test_aquapseudo", "pmod_s0 pseudo-gaps")):
    r = j(f"{run}/rawgbm_{tag}.json")
    if r is None:
        row(lab, "pending", "", "", "", "", "")
        continue
    rk, cal = r["ranking"], r["calibration"]
    cg = cal["group"]["heads"]
    cc = [v for k, v in cal.items() if k.startswith("cluster")][0]["heads"]
    trio = lambda dct, k: " / ".join(f"{dct[h][k]['mean']:.3f}" for h in ("raw_gbm", "evid_rm", "feat"))
    row(lab, f"{r['model']['r2_log_error_dev_holdout']:.3f}", ci(rk["raw_gbm_vs_evid_rm"]), ci(rk["feat_vs_raw_gbm"]),
        trio(cg, "cov_ge") + f" [{cg['raw_gbm']['cov_ge']['p05']:.3f}, {cg['raw_gbm']['cov_ge']['p95']:.3f}]",
        trio(cc, "cov_ce"), " / ".join(f"{1e3 * cg[h]['is_entry']['mean']:.1f}" for h in ("raw_gbm", "evid_rm", "feat")))
H("T11f Joint mean–variance comparator (§1.4i; UnCRtainTS-type learned uncertainty: the same U-Net with per-band σ outputs, "
  "fine-tuned jointly with Gaussian NLL from plong_s0 for 20k iterations) vs the evidence-based pipeline (plong_s0 + heads) on "
  "IDENTICAL hidden entries; each score ranks its own predictor's errors. ×10⁻³; differences joint − comparator with paired "
  "group-bootstrap 95% CI (negative = joint lower); coverage group-unit calibration, 50 draws",
  ["condition", "point MAE joint / plong_s0", "MAE@80 joint / evid_rm / feat / feat_tta", "oracle MAE@80 joint / plong_s0",
   "MAE@80 joint − evid_rm", "AURC₀.₅ joint − evid_rm", "pixel-90 cov ge joint / evid_rm / feat / feat_tta", "IS joint / evid_rm"])
for t, lab in (("test_primary", "S2 test"), ("test_stress", "S2 wider gaps"), ("test_block2d", "S2 2-D blocks")):
    r = j(f"ev3_joint/jointcmp_{t}.json")
    if r is None:
        row(lab, "pending", "", "", "", "", "", "")
        continue
    sl, pdif, cl = r["selective"], r["paired_differences"]["joint_minus_evid_rm"], r["calibration"]
    f_ = lambda x: f"{1e3 * x['est']:+.3f} [{1e3 * x['lo']:+.3f}, {1e3 * x['hi']:+.3f}]"
    row(lab, f"{1e3 * r['point_mae']['joint']:.3f} / {1e3 * r['point_mae']['plong_s0']:.3f}",
        " / ".join(f"{1e3 * sl[m]['mae80']:.3f}" for m in ("joint", "evid_rm", "feat", "feat_tta")),
        f"{1e3 * sl['oracle_joint']['mae80']:.3f} / {1e3 * sl['oracle_plong']['mae80']:.3f}", f_(pdif["mae80"]), f_(pdif["aurc"]),
        " / ".join(f"{cl[m]['cov_ge']['mean']:.3f}" for m in ("joint", "evid_rm", "feat", "feat_tta")),
        f"{1e3 * cl['joint']['is_entry']['mean']:.1f} / {1e3 * cl['evid_rm']['is_entry']['mean']:.1f}")
# ======================================================================= final-review analyses (RESEARCH.md §1.4j)
TCH = ("feat", "feat_tta", "evid", "feat_rm", "evid_rm")
TCT = (("test_primary", "S2 test"), ("test_stress", "S2 wider gaps"), ("test_block2d", "S2 2-D blocks"), ("test_stripes_w64", "S2 1.28 km stripes"))
TCC = (("ev3_tc_p", "cal_primary"), ("ev3_tc_p", "cal_broad"), ("ev3_tc_b", "cal_primary"), ("ev3_tc_b", "cal_broad"))
H("T12 Training × calibration factorial (§1.4j J1): fixed predictor plong_s0; heads trained on PRIMARY or BROAD masks × calibration "
  "on PRIMARY or BROAD masks; cluster-unit calibration; cells = cluster-equal pixel-90 coverage / cluster-equal block-90 coverage; "
  "mean width ×10⁻³; entry-pooled IS ×10⁻³ (50 draws)",
  ["condition", "score", "PRIMARY heads × PRIMARY cal", "PRIMARY heads × BROAD cal", "BROAD heads × PRIMARY cal", "BROAD heads × BROAD cal"])
for t, lab in TCT:
    rs = [j(f"{run}/confdetail_{t}_cal{c_}_cumacro2deg.json") for run, c_ in TCC]
    for h in TCH:
        cells = []
        for r in rs:
            hh = (r or {}).get("heads", {}).get(h)
            if not hh:
                cells.append("pending")
                continue
            dd = hh["draws"]
            cells.append(f"{dd['cov_ce']['mean']:.3f} / {dd['cov_blk_ce']['mean']:.3f}; w {1e3 * dd['width_entry']['mean']:.1f}; "
                         f"IS {1e3 * dd['is_entry']['mean']:.1f}")
        row(lab, h, *cells)
    jp, jb = j(f"ev3_joint/jointcmp_{t}.json") or j(f"ev3_joint/jointcmp2_{t}_cal_primary_vs_ev3.json"), j(f"ev3_joint/jointcmp2_{t}_cal_broad_vs_ev3_tc_p.json")
    jf = j(f"ev3_joint_broad/jointcmp2_{t}_cal_broad_vs_ev3_tc_b.json")
    jc_ = lambda r: "—" if r is None else f"{r['calibration_cluster']['joint']['cov_ce']['mean']:.3f}; IS {1e3 * r['calibration_cluster']['joint']['is_entry']['mean']:.1f}"
    row(lab, "joint network (own predictor)", jc_(jp), jc_(jb), "n/a", (jc_(jf) + " (BROAD-fitted network)") if jf else "—")
H("T13 Interval score with the coverage weighting (§1.4j J2): IS averaged within groups, then clusters (×10⁻³), mean over 50 draws, by "
  "calibration unit; contrasts IS(score) − IS(evid_rm), paired test-cluster bootstrap 95% CI (positive = evid_rm lower), then the "
  "5–95% spread of the contrast over calibration draws (calibration variability, a different quantity)",
  ["condition", "calibration unit", "score", "IS cluster-equal", "IS entry-pooled", "IS − evid_rm [95% CI]", "draw spread of the contrast"])
for run, t, lab in (("ev3_raw", "test_primary", "S2 test"), ("ev3_raw", "test_stress", "S2 wider gaps"), ("ev3_raw", "test_block2d", "S2 2-D blocks"),
                    ("ev3_aq_raw", "test_aquapseudo", "pmod_aq pseudo-gaps"), ("ev3_mod_b6_raw", "test_aquapseudo", "pmod_b6 pseudo-gaps"),
                    ("ev3_mod_raw", "test_aquapseudo", "pmod_s0 pseudo-gaps")):
    r = j(f"{run}/refis_{t}.json")
    if r is None:
        row(lab, "pending", "", "", "", "", "")
        continue
    for u in ("cluster", "group"):
        for h, hh in r[u]["heads"].items():
            q = r[u]["minus_evid_rm"].get(h)
            row(lab, f"{r['cluster_name'] if u == 'cluster' else 'group'}", h, f"{1e3 * hh['is_ce']['mean']:.1f}", f"{1e3 * hh['is_entry']:.1f}",
                "ref." if q is None else f"{1e3 * q['est']:+.1f} [{1e3 * q['lo']:+.1f}, {1e3 * q['hi']:+.1f}]",
                "" if q is None else f"[{1e3 * q['draw_p05']:+.1f}, {1e3 * q['draw_p95']:+.1f}]")
H("T14 Reference coverage across stripe widths (§1.4j J3): cluster-unit calibration on PRIMARY masks, cluster-equal pixel-90 coverage / "
  "block-90 coverage, 50 draws; joint network on identical entries",
  ["width (m)", "feat", "feat_tta", "evid", "feat_rm", "evid_rm", "joint"])
for w_ in (1, 2, 4, 8, 16, 32, 64):
    r, jr_ = j(f"ev3/confdetail_test_stripes_w{w_}_calcal_primary_cumacro2deg.json"), j(f"ev3_joint/jointcmp2_test_stripes_w{w_}_cal_primary_vs_ev3.json")
    cc = []
    for h in TCH:
        hh = (r or {}).get("heads", {}).get(h)
        cc.append("—" if not hh else f"{hh['draws']['cov_ce']['mean']:.3f} / {hh['draws']['cov_blk_ce']['mean']:.3f}")
    row(20 * w_, *cc, "—" if jr_ is None else f"{jr_['calibration_cluster']['joint']['cov_ce']['mean']:.3f}")
H("T15 Coverage mechanism (§1.4j J4, descriptive): q90(|e|/s) relative to the reference calibration quantile, by depth into the gap "
  "(pixels to the nearest observed pixel); 1 = the calibrated scale keeps pace with error; last column mean |e| ×10⁻³ of plong_s0",
  ["condition", "depth", "share of entries", "feat", "feat_tta", "evid", "feat_rm", "evid_rm", "joint", "mean |e|"])
mech = j("ev3/mechanism.json")
for t, lab in TCT if mech else ():
    rr = mech[t]
    depths = [b["depth"] for b in rr["evid_rm"]["bins"]]
    n_ = sum(b["n"] for b in rr["evid_rm"]["bins"])
    for k_, dp in enumerate(depths):
        b0 = rr["evid_rm"]["bins"][k_]
        g_ = lambda h: next((f"{b['q90_ratio']:.2f}" for b in rr.get(h, {}).get("bins", []) if b["depth"] == dp), "—")
        row(lab, dp, f"{100 * b0['n'] / n_:.1f}%", *[g_(h) for h in (*TCH, "joint")], f"{1e3 * b0['mean_err']:.2f}")
H("T16 Inference cost, one protocol (§1.4j J5): all methods measured in the same run on a GPU shared with other users, median over 30 "
  "batches (ms per 256×256 chip); boosted model = its prediction step on the batch's scored hidden entries (CPU) plus its measured inputs",
  ["run", "time", "U-Net", "feat", "feat_tta", "evid", "feat_rm", "evid_rm", "joint", "raw_dis", "raw_rm", "raw_gbm", "GPU util at end"])
TALL = [r for r in (j(f"ev3/timing_all_r{k_}.json") for k_ in (1, 2, 3)) if r]
for k_, r in enumerate(TALL, 1):
    mm = r["method_ms_per_chip"]
    row(f"r{k_}", r["time"], f"{r['ms_per_chip']['unet']:.1f}", *[f"{mm[m]:.1f}" for m in ("feat", "feat_tta", "evid", "feat_rm", "evid_rm", "joint", "raw_dis", "raw_rm", "raw_gbm")],
        "; ".join(r["gpu_util_at_end"]))
if TALL:
    best = min(TALL, key=lambda t: t["method_ms_per_chip"]["evid_rm"])
    row("× feat, fastest run", best["time"], "", *[f"{best['method_ms_per_chip'][m] / best['method_ms_per_chip']['feat']:.2f}" for m in ("feat", "feat_tta", "evid", "feat_rm", "evid_rm", "joint", "raw_dis", "raw_rm", "raw_gbm")], "")
H("T17 Published comparator, within-class local fitting (Shen et al. 2011; our port, default k = 8, window 128 px; §1.4j J8): MAE ×10⁻³ on "
  "identical entries (S2 subset: chip index % 6 = 0), and WCLF − other with paired bootstrap 95% CI over groups (S2) or whole tiles (Aqua)",
  ["condition", "entries", "WCLF", "neural reconstructor", "local PCA", "ridge", "WCLF − reconstructor", "WCLF − local PCA"])
for run, t, lab in (("ev3", "test_primary", "S2 test"), ("ev3", "test_stress", "S2 wider gaps"), ("ev3", "test_block2d", "S2 2-D blocks"),
                    ("ev3_aq", "test_aquapseudo", "Aqua b6 pseudo-gaps (pmod_aq)")):
    r = j(f"{run}/wclf_{t}.json")
    if r is None:
        row(lab, "pending", "", "", "", "", "", "")
        continue
    m_, p_ = r["mae"], r["paired"]
    f_ = lambda x: f"{1e3 * x['est']:+.3f} [{1e3 * x['lo']:+.3f}, {1e3 * x['hi']:+.3f}]"
    row(lab, f"{r['n_entries']:,}", *[f"{1e3 * m_[k]:.2f}" for k in ("wclf", "reconstructor", "local", "ridge")], f_(p_["wclf_minus_reconstructor"]), f_(p_["wclf_minus_local"]))
H("T18 Joint-comparator scope (§1.4j J7): second seed (joint_s1 from plong_s1) and BROAD regime (joint_broad from plong_broad, BROAD masks, "
  "BROAD calibration); each compared with the listed evidence run on identical entries; cluster-unit calibration, cluster-equal coverage",
  ["comparison", "condition", "point MAE joint / reference", "MAE@80 joint / evid_rm", "MAE@80 joint − evid_rm", "coverage joint / evid_rm", "IS joint / evid_rm"])
for jr_, ev_, cal_, tests_, lab in (("ev3_joint", "ev3", "cal_primary", None, "joint_s0 vs plong_s0 heads"),
                                    ("ev3_joint_s1", "ev3", "cal_primary", ("test_primary", "test_stress", "test_block2d"), "joint_s1 vs plong_s0 heads"),
                                    ("ev3_joint_broad", "ev3_tc_b", "cal_broad", ("test_primary", "test_stress", "test_block2d"), "joint_broad vs BROAD heads on plong_s0"),
                                    ("ev3_joint_broad", "ev3_broad2", "cal_broad", ("test_primary", "test_block2d", "test_broad"), "joint_broad vs BROAD heads on plong_broad")):
    for t in (tests_ or ("test_primary", "test_stress", "test_block2d")):
        r = j(f"ev3_joint/jointcmp_{t}.json") if tests_ is None else j(f"{jr_}/jointcmp2_{t}_{cal_}_vs_{ev_}.json")
        if r is None:
            row(lab, t, "pending", "", "", "", "")
            continue
        sl, cl, pd_ = r["selective"], r["calibration_cluster"], r["paired_differences"]["joint_minus_evid_rm"]["mae80"]
        pm = r["point_mae"]
        row(lab, t, f"{1e3 * pm['joint']:.3f} / {1e3 * pm.get('ev', pm.get('plong_s0')):.3f}", f"{1e3 * sl['joint']['mae80']:.3f} / {1e3 * sl['evid_rm']['mae80']:.3f}",
            f"{1e3 * pd_['est']:+.3f} [{1e3 * pd_['lo']:+.3f}, {1e3 * pd_['hi']:+.3f}]", f"{cl['joint']['cov_ce']['mean']:.3f} / {cl['evid_rm']['cov_ce']['mean']:.3f}",
            f"{1e3 * cl['joint']['is_entry']['mean']:.1f} / {1e3 * cl['evid_rm']['is_entry']['mean']:.1f}")
H("T12b Factorial contrasts (§1.4k K1): paired test-cluster bootstrap 95% CI of coverage differences (pp), mean over 50 draws; in braces the "
  "5–95% spread of the same contrast over calibration draws (calibration variability, a different quantity). Base = narrow heads × narrow calibration",
  ["condition", "score", "broad calibration − base", "broad heads − base", "both − base", "evid_rm (base) − this score (broad heads, narrow cal)"])
for t, lab in TCT:
    r = j(f"ev3_tc_b/factorial_{t}.json")
    if r is None:
        row(lab, "pending", "", "", "", "")
        continue
    f_ = lambda x: f"{100 * x['est']:+.1f} [{100 * x['lo']:+.1f}, {100 * x['hi']:+.1f}] {{{100 * x['draw_p05']:+.1f}, {100 * x['draw_p95']:+.1f}}}"
    for h in TCH:
        x = r["heads"][h]
        row(lab, h, f_(x["broad_cal_minus_base"]), f_(x["broad_heads_minus_base"]), f_(x["both_minus_base"]), f_(x["remask_base_minus_broad_heads"]))
H("T18b Broad-mask joint network, interval score with the coverage weighting (§1.4k K3): cluster-unit calibration on BROAD masks; IS averaged "
  "within groups then clusters ×10⁻³; contrast joint − evid_rm with paired test-cluster 95% CI, then the spread over calibration draws",
  ["comparison", "condition", "IS joint", "IS evid_rm", "joint − evid_rm [95% CI]", "draw spread"])
for ev_, tests_, lab in (("ev3_broad2", ("test_primary", "test_broad", "test_block2d"), "vs BROAD heads on the BROAD U-Net"),
                         ("ev3_tc_b", ("test_primary", "test_stress", "test_block2d"), "vs BROAD heads on the original U-Net")):
    for t in tests_:
        r = j(f"ev3_joint_broad/refis2_{t}_vs_{ev_}.json")
        if r is None:
            row(lab, t, "pending", "", "", "")
            continue
        hh, q = r["cluster"]["heads"], r["cluster"]["minus_evid_rm"]["joint"]
        row(lab, t, f"{1e3 * hh['joint']['is_ce']['mean']:.1f}", f"{1e3 * hh['evid_rm']['is_ce']['mean']:.1f}",
            f"{1e3 * q['est']:+.1f} [{1e3 * q['lo']:+.1f}, {1e3 * q['hi']:+.1f}]", f"[{1e3 * q['draw_p05']:+.1f}, {1e3 * q['draw_p95']:+.1f}]")
te = j("ev3_aq/terra_exact_test.json")
H("T8d Terra decision contrast, exact check (§1.4j J6): fewer disagreements with Terra than the literal margin at t = 0.1, 90% decided "
  "(percentage points), whole-tile bootstrap 95% CI on the same 500 tile draws",
  ["score", "exact", "binned K = 2,000", "binned K = 4,000"])
if te:
    f_ = lambda x: f"{100 * x['est']:.4f} [{100 * x['lo']:.4f}, {100 * x['hi']:.4f}]"
    for h in ("evid_rm", "feat"):
        row(h, f_(te["exact"][f"{h}_fewer_than_margin"]), f_(te["binned"][f"K2000_{h}"]), f_(te["binned"][f"K4000_{h}"]))
else:
    row("pending", "", "", "")
td = j("ev3_aq/terra_decision_test.json")
H("T8c Application example with an independent reference (§1.4h R5-2): NDMI-type class ND(NIR, b6) > t at GENUINELY DEAD Aqua b6 "
  "pixels from the pmod_aq reconstruction vs the class from same-period Terra b6; disagreement with Terra among the most "
  "confident decided entries (literal margin or standardized margin per head); contrasts = fewer disagreements (percentage points) "
  "with whole-tile 95% CI; floor = observed Aqua vs Terra on working detectors",
  ["t", "all eligible", "working-detector floor", "90% decided: margin / const / feat / feat_tta / evid_rm",
   "evid_rm fewer than margin @90% [CI]", "evid_rm fewer than feat @90%", "evid_rm fewer than feat_tta @90%", "feat fewer than margin @90%"])
if td:
    for t, v in td["thresholds"].items():
        a9 = v["at"]["0.9"]
        pc = lambda x: f"{100 * x['est']:+.2f} [{100 * x['lo']:+.2f}, {100 * x['hi']:+.2f}]"
        row(t, f"{100 * v['base_disagreement']:.2f}%", f"{100 * td['working_detector_floor'][t]['disagreement']:.2f}%",
            " / ".join(f"{100 * a9[m]:.2f}%" for m in ("margin", "const", "feat", "feat_tta", "evid_rm")),
            pc(v["evid_rm_fewer_than_margin@0.9"]), pc(v["evid_rm_fewer_than_feat@0.9"]), pc(v["evid_rm_fewer_than_feat_tta@0.9"]),
            pc(v["feat_fewer_than_margin@0.9"]))
else:
    row("pending", "", "", "", "", "", "", "")
dt = j("ev3_raw/determinism.json")
if dt:
    L.append(f"\nDeterminism check (`ev3_raw` re-dump vs `ev3`, identical masks; unique keys, identical reference values and "
             f"finite values asserted): max |Δ| prediction {dt['max_abs_xhat']:.1e}, "
             f"scales {', '.join(f'{k} {v:.1e}' for k, v in dt['max_abs_scale'].items())}; entries matched {dt['n_matched']:,}, "
             f"unmatched {dt['n_only_a'] + dt['n_only_b']}.\n")
H("T11c Frozen raw-score specification (fit_raw_spec.py on the DEV split; per band B11 / B12 or b6: floor = max(5th percentile, "
  "1e-6), fill = dev median for entries without a raw value; raw_fit = OLS of log(|error| + 1e-4) on the logs of the four raw "
  "scores) and share of entries floored / imputed in each split and test condition (raw_fit inherits the imputed inputs; it has "
  "no missingness indicator). Fitting data: S2 scores on S2 dev PRIMARY masks; MODIS scores on genuine-Aqua dev pseudo-gaps of "
  "the same predictor (supervised for raw_fit)",
  ["run (dev tag)", "score", "floor / fill ×10⁻³", "dev: floored / imputed", "cal: floored / imputed",
   "test conditions: floored / imputed (S2: test · wider gaps · 2-D blocks)",
   "raw_fit coefficients [1, dis, var, rm, audit]; R² of log\\|error\\| (dev)"])
for run, cdj in (("ev3_raw", ["ev3_raw/confdetail_test_primary_calcal_primary.json", "ev3_raw/confdetail_test_stress_calcal_primary.json",
                              "ev3_raw/confdetail_test_block2d_calcal_primary.json"]),
                 *[(f"ev3_{m}_raw", [f"ev3_{m}_raw/confdetail_test_aquapseudo_calcal_aquapseudo.json"]) for m, _ in MODELS]):
    rs = None
    for f in sorted(glob.glob(f"{R}/{run}/raw_spec_*.json")):
        if not f.endswith(".prov.json"):
            rs = j(os.path.relpath(f, R))
    if rs is None:
        row(run, "pending", "", "", "", "", "")
        continue
    cdms = [(j(c) or {}).get("meta", {}) for c in cdj]
    cdm = cdms[0]
    def fr(cnt, h):
        v = (cnt or {}).get(h)
        return " · ".join(f"{100 * x['floored'] / x['n']:.1f}% / {100 * x['imputed'] / x['n']:.2f}%" for x in v.values()) if v else "—"
    for h in ("raw_dis", "raw_var", "raw_audit", "raw_rm", "raw_fit"):
        keys = sorted(k for k in rs["spec"] if k.startswith(h + "|"))
        if not keys:
            continue
        if h == "raw_fit":
            row(f"{run} ({rs['fit_tag']})", h, "—", "—", "—", "—",
                " · ".join("[" + ", ".join(f"{c:.2f}" for c in rs["spec"][k]["coef"]) + "]" for k in keys)
                + "; R² " + " / ".join(f"{v:.3f}" for v in rs.get("raw_fit_r2_log_error", {}).values() if v == v))
        else:
            row(f"{run} ({rs['fit_tag']})", h, " · ".join(f"{1e3 * rs['spec'][k][0]:.3f} / {1e3 * rs['spec'][k][1]:.3f}" for k in keys),
                fr(rs.get("counts_on_fit_split"), h), fr(cdm.get("raw_counts_cal"), h),
                " ‖ ".join(fr(c.get("raw_counts_test"), h) for c in cdms), "")
ec = j("ev3/elig_check.json")
H("T9c Index eligibility: reference side (NIR + true SWIR ≥ 0.05; defines the region estimands) vs prediction side (NIR + "
  "reconstructed SWIR ≥ 0.05; used by the decision rule); hidden entries",
  ["condition", "index", "reference-eligible", "prediction-eligible", "disagree (ref only / pred only)",
   "valid region pixels excluded by the reference rule"])
for t, v in (ec or {}).items():
    for ix, x in v.items():
        row(t, ix.upper(), f"{100 * x['ref_eligible']:.2f}%", f"{100 * x['pred_eligible']:.2f}%",
            f"{100 * x['disagree']:.3f}% ({100 * x['ref_only']:.3f}% / {100 * x['pred_only']:.3f}%)",
            f"{100 * x['region_valid_excluded_by_ref']:.2f}%")

# ======================================================================= 6b. guidance removal across seeds
H("T6b Guidance-band removal across training seeds (test, frozen PRIMARY calibrator of each run): pixel-90 coverage / MAE@80 ×10⁻³",
  ["run (what differs)", "condition", "U-Net MAE", "feat", "evid", "evid_rm"])
for run, lab in (("ev3", "main (seed 0)"), ("ev3_rep1", "heads retrained, seed 1"), ("ev3_rep2", "heads retrained, seed 2"),
                 ("ev3_s1", "U-Net + heads, seed 1"), ("ev3_s2", "U-Net + heads, seed 2")):
    sw_ = j(f"{run}/sweep.json") if run == "ev3" else j(f"{run}/sweep_drop.json")
    if sw_ is None:
        row(lab, "pending", "", "", "", "")
        continue
    for s_ in sorted(sw_, key=lambda r: r["tag"]):
        if s_["tag"] not in ("test_drop_0-1-2", "test_drop_3-4-5"):
            continue
        row(lab, {"test_drop_0-1-2": "B2–B4 removed", "test_drop_3-4-5": "B5–B7 removed"}[s_["tag"]], f3(s_["mae_xhat"]),
            *[f"{s_[f'px90cov_{h}']:.3f} / {f3(s_.get(f'mae80_{h}'))}" if f"px90cov_{h}" in s_ else "—" for h in ("feat", "evid", "evid_rm")])

# ======================================================================= 10c. training histories
H("T10c Head-training histories (launches and resumptions from checkpoints; arms compared ACROSS runs come from uninterrupted runs "
  "with identical loader configuration and seed; first-15-batch fingerprints compared: runs sharing a letter have identical "
  "fingerprints; different letters are expected where data, predictor or seed differ)",
  ["run", "predictor / sensor / masks / seed", "arms", "launches", "resumed", "fingerprint group"])
FPG = {}
for f in sorted(glob.glob("/root/sate/queue/logs/fh3_*.log")):
    run = os.path.basename(f)[:-4]
    txt = open(f).read()
    pv = j(f"{run}/provenance_train.json") or {}
    ar, env = pv.get("args", {}), pv.get("env") or {}
    fpr = j(f"{run}/batch_fingerprint.json")
    grp = "—" if fpr is None else FPG.setdefault(json.dumps(fpr, sort_keys=True), "ABCDEFGHIJKLMNOP"[len(FPG)])
    row(run, f"{ar.get('point', '')} / {env.get('EVIREST_SENSOR', 's2')} / {ar.get('spec', '')}{'+' + ar['real_mask'] if ar.get('real_mask') else ''} / "
        f"{ar.get('seed', '')}", ar.get("variants", ""), txt.count(" launch gpu="), txt.count("RESUMED"), grp)

# ======================================================================= manifest
man = {}
for run in sorted(USED):
    for p in sorted(p for p in glob.glob(f"{R}/{run}/provenance_*.json") if not p.endswith(".prov.json")):
        x = json.load(open(p))
        man[f"{run}/{os.path.basename(p)}"] = dict(code_version=compute_version(x["code_files"]), script=x["script"],
                                                    script_sha=x["script_sha"], checkpoints=x["checkpoints"], time=x["time"])
heads = sorted({os.path.dirname(c).split("/")[-1] for v in man.values() for c in v["checkpoints"] if "/head_" in c})
for h in heads:
    p = f"{R}/{h}/provenance_train.json"
    if os.path.exists(p):
        x = json.load(open(p))
        man[f"{h}/provenance_train.json"] = dict(code_version=compute_version(x["code_files"]), script=x["script"],
                                                 script_sha=x["script_sha"], time=x["time"])
versions = sorted({v["code_version"] for v in man.values()})
# lineage of every table-source output: sidecar <output>.prov.json (script hash, analysis/compute versions, input hashes)
lineage, stale, missing, broken = {}, [], [], {}
SCRIPT_SHA = {}
_CHAIN = {}


def verify_chain(out_path, depth=0):
    """Recursive lineage check of one output: its sidecar exists, recorded exit status ok, the output file still has the
    recorded content hash, no input changed during the run, every hashed input still has its recorded hash, and the same
    holds for every input that itself carries a sidecar (dumps carry provenance records instead)."""
    if out_path in _CHAIN:
        return _CHAIN[out_path]
    sc = out_path + ".prov.json"
    if not os.path.exists(sc):
        _CHAIN[out_path] = [f"no sidecar: {os.path.relpath(out_path, '/root/sate')}"]
        return _CHAIN[out_path]
    x = json.load(open(sc))
    pr = []
    if x.get("status", "ok") != "ok":
        pr.append(f"status {x['status']}")
    if file_sha(out_path) != x["output_sha"]:
        pr.append("output changed after its sidecar")
    for i in x["inputs"]:
        ip = os.path.join("/root/sate", i["path"])
        if i.get("changed_during_run"):
            pr.append(f"input changed during run: {i['path']}")
        if not os.path.exists(ip):
            pr.append(f"input missing: {i['path']}")
            continue
        if i.get("sha") and file_sha(ip) != i["sha"]:
            pr.append(f"input changed since: {i['path']}")
        if os.path.exists(ip + ".prov.json") and depth < 20:
            pr += [f"{i['path']} <- {q}" for q in verify_chain(ip, depth + 1)]
    _CHAIN[out_path] = pr
    return pr
for f in sorted(USED_FILES):
    rel = os.path.relpath(f, "/root/sate")
    sc = f + ".prov.json"
    if not os.path.exists(sc):
        missing.append(rel)
        continue
    x = json.load(open(sc))
    spath = os.path.join("/root/sate", x["script"])
    if spath not in SCRIPT_SHA:
        SCRIPT_SHA[spath] = _sha(spath) if os.path.exists(spath) else None
    if SCRIPT_SHA[spath] != x["script_sha"]:
        stale.append(rel)
    problems = verify_chain(f)
    if problems:
        broken[rel] = problems
    lineage[rel] = dict(output_sha=x["output_sha"], script=x["script"], script_sha=x["script_sha"], argv=x["argv"],
                        analysis_version=x["analysis_version"], compute_version=x["compute_version"], finished=x["finished"],
                        inputs=[{k: v for k, v in i.items() if k in ("path", "sha", "code_version")} for i in x["inputs"]])
in_versions = sorted({i.get("code_version") for v in lineage.values() for i in v["inputs"] if i.get("code_version")})
ana_versions = sorted({v["analysis_version"] for k, v in lineage.items() if "/timing_" not in k})  # timing runs: measurements
tim_versions = sorted({v["analysis_version"] for k, v in lineage.items() if "/timing_" in k})
json.dump(dict(code_versions=versions, input_code_versions=in_versions, analysis_versions=ana_versions,
               n_table_sources=len(USED_FILES), n_with_lineage=len(lineage), stale_script=stale, missing_lineage=missing,
               broken_chain=broken,
               lineage=lineage, artifacts=man), open(OUT_MAN, "w"), indent=1)
L.insert(0, f"# v3 result tables (generated by paper/build_v3_tables.py)\n\nComputational code version behind every dump and "
            f"head used: **{', '.join(versions) or 'pending'}** ({len(man)} dump/training provenance records). "
            f"Table sources: {len(USED_FILES)} stored outputs, {len(lineage)} with a lineage record (script hash, analysis-code "
            f"version, content hashes of inputs); input code versions {', '.join(in_versions) or '—'}; analysis-code versions "
            f"{', '.join(ana_versions) or '—'} (timing measurements, not re-run: {', '.join(tim_versions) or '—'}); outputs whose "
            f"producing script has changed since: {len(stale)}; outputs whose "
            f"recursive lineage check fails (status, output or input hashes): {len(broken)}; without lineage: "
            f"{len(missing)} (`paper/manifest_v3.json`)"
            + (lambda tr, tm: f": {len(tr)} head-training records (themselves provenance: code version, arguments, checkpoints), "
                              f"{len(tm)} timing measurements made before lineage recording"
                              + (f", {len(missing) - len(tr) - len(tm)} other" if len(missing) > len(tr) + len(tm) else ""))(
                [m for m in missing if m.endswith(("provenance_train.json", "batch_fingerprint.json"))],
                [m for m in missing if "/timing_" in m])
            + ".\n")
open(OUT_MD, "w").write("\n".join(L) + "\n")
print("wrote", OUT_MD, "and", OUT_MAN, "| code versions:", versions)
