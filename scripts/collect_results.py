"""Collect final reports into markdown tables (prints; paste into RESEARCH.md)."""
import json, os, glob
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, "runs", *p)
SHOW = ["const", "geom", "feat", "ens", "feat_ens", "dis", "cond", "audit", "cond_audit", "evid_nofeat",
        "evid@g5", "feat_rm", "evid", "evid_ens", "evid_rm", "evid_rm_ens", "oracle", "random"]


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def rel_table(rep, title):
    if rep is None:
        return f"\n_{title}: pending_\n"
    sel, conf, pair = rep["selective"], rep.get("conformal", {}), rep.get("paired", {})
    out = [f"\n**{title}** — {rep['n_entries']:,} hidden entries, {rep['n_groups']} groups\n",
           "| score | AURC₀.₅ ×10³ | MAE@80 ×10³ | Δ vs main: AURC [95% CI] | rel. MAE@80 [95% CI] | px90 cov / width ×10³ | blk90 cov / width ×10³ | idx AURC ×10³ |",
           "|---|---|---|---|---|---|---|---|"]
    for n in [s for s in SHOW if s in sel] + [s for s in sel if s not in SHOW]:
        v = sel[n]
        p = pair.get(f"daurc_{n}")
        q = pair.get(f"rel_mae80_{n}")
        ps = f"{p['est'] * 1e3:+.3f} [{p['lo'] * 1e3:+.3f}, {p['hi'] * 1e3:+.3f}]" if p else "—"
        qs = f"{100 * q['est']:+.1f}% [{100 * q['lo']:+.1f}, {100 * q['hi']:+.1f}]" if q else "—"
        c = conf.get(n)
        cs = f"{c['pixel_90']['coverage']:.3f} / {c['pixel_90']['width_mean'] * 1e3:.2f}" if c else "—"
        bs = f"{c['block_90']['coverage']:.3f} / {c['block_90']['width_mean'] * 1e3:.2f}" if c else "—"
        out.append(f"| {n} | {v['aurc'] * 1e3:.3f} | {v['mae@80'] * 1e3:.3f} | {ps} | {qs} | {cs} | {bs} | {v['aurc_index'] * 1e3:.3f} |")
    pt = rep.get("point", {})
    if pt:
        out.append("\nPoint accuracy (hidden entries, equal-weight bands): " + "; ".join(
            f"{k} MAE {v['mae'] * 1e3:.2f} RMSE {v['rmse'] * 1e3:.2f}" for k, v in pt.items()) + " (×10⁻³)")
    return "\n".join(out)


def main():
    blocks = []
    for run, tags in [("ev_main", ["test_primary", "geo_primary", "test_stress", "geo_stress", "dev_primary"]),
                      ("ev_ens", ["test_primary", "geo_primary"]), ("ev_s1", ["test_primary", "geo_primary"]),
                      ("ev_s2", ["test_primary", "geo_primary"]), ("ev_small", ["test_primary", "geo_primary"]),
                      ("ev_l7", ["test_primary", "geo_primary"])]:
        for t in tags:
            blocks.append(rel_table(load(R(run, f"report_{t}.json")), f"{run} / {t}"))
    for p in sorted(glob.glob(R("ev_l7", "report_*_slc*.json"))):
        blocks.append(rel_table(load(p), "ev_l7 / " + os.path.basename(p)[7:-5]))
    did = sorted(glob.glob(R("ev_main", "did_*.json")))
    if did:
        blocks.append("\n**H1-shift difference-in-differences** (gap = ref − main; DiD = gap_b − gap_a; >0 ⇒ larger advantage under shift)\n")
        blocks.append("| comparison | metric | gap A [CI] | gap B [CI] | DiD [CI] | P(DiD ≤ 0) |\n|---|---|---|---|---|---|")
        for p in did:
            d = load(p)
            for k, sc, unit in (("daurc", 1e3, "×10⁻³"), ("rel80", 100, "%")):
                v = d[k]
                blocks.append(f"| {os.path.basename(p)[4:-5]} | {k} ({unit}) | {v['a'] * sc:+.3f} [{v['a_ci'][0] * sc:+.3f}, {v['a_ci'][1] * sc:+.3f}] | "
                              f"{v['b'] * sc:+.3f} [{v['b_ci'][0] * sc:+.3f}, {v['b_ci'][1] * sc:+.3f}] | "
                              f"{v['did'] * sc:+.3f} [{v['did_ci'][0] * sc:+.3f}, {v['did_ci'][1] * sc:+.3f}] | {v['p_did_le0']:.3f} |")
    sw = R("ev_main", "sweep.md")
    if os.path.exists(sw):
        blocks.append("\n**Fixed-geometry sweep / shuffle / evidence removal (test, frozen primary calibrator)**\n")
        blocks.append(open(sw).read())
    for p in sorted(glob.glob(R("ev_main", "downstream_*.json"))):
        blocks.append(f"\n**Downstream area summaries** ({os.path.basename(p)})\n```\n{json.dumps(load(p), indent=1)[:3000]}\n```")
    for p in sorted(glob.glob(R("ev_main", "ambiguity_*.json"))):
        blocks.append(f"\n**Ambiguity test** ({os.path.basename(p)})\n```\n{json.dumps(load(p)['summary'], indent=1)}\n```")
    print("\n".join(blocks))


if __name__ == "__main__":
    main()
