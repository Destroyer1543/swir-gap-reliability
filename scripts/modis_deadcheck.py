"""Do working-detector (pseudo-dead) targets represent the genuinely dead Aqua b6 pixels? (review round 2, R1)

Pseudo-dead targets: a donor chip's dead-detector pattern placed on this chip's working detectors of the genuine
Aqua product (reference available). Dead targets: the chip's own dead-detector pixels (deployment; only a
Terra b6 reference, not used here except for the descriptive cross-check elsewhere).
Reported (b6 only):
 1. geometry: distance to the nearest available b6 pixel (depth) distribution, pseudo vs dead;
 2. inputs of the reliability heads at targets: scale and evidence-feature distributions (quantiles, KS);
 3. pseudo-dead coverage / width / MAE by depth bin, view-zenith tercile and detector QC class (ideal 0000 vs
    noisy 0111), with the deployed calibrator (one CAL entry per group, draw 0) and the 50-draw mean;
 4. pseudo-dead coverage re-weighted to the dead-pixel distribution of (depth bin x scale decile) and of
    (depth bin x view-zenith tercile): an estimate of dead-pixel coverage under the stated assumption that,
    within these strata, errors relative to the scale are exchangeable between working and dead detectors
    (not verifiable without an Aqua reference at dead pixels).

Review round 3 additions: re-weighting diagnostics (stratum sample sizes, dead mass without pseudo support,
importance-weight concentration / effective sample size), whole-tile bootstrap of the pseudo and re-weighted
coverage (tiles resampled jointly for pseudo and dead targets, deployed calibrator fixed), sensitivity to
within-stratum error inflation (dead-pixel standardized errors k x pseudo ones; k at which the re-weighted
coverage reaches 0.85 / 0.80), donor provenance (same location / same tile / any chip; donor period differs).
Transport simulation (--dead_has_truth): on intact Terra b6 both constructions are observable (pseudo: donor
pattern on working pixels with the own pattern unavailable; dead: targets = the own pattern), so the actual
dead-target coverage under the pseudo calibrator is reported next to the re-weighted estimate; --cal_dead adds
the calibrator built on the dead construction itself (reference).

usage: modis_deadcheck.py RUN [--split test] [--cal cal_aquapseudo] [--heads feat,feat_tta,evid_rm]
       [--pseudo aquapseudo --dead aquadead --vzen aqua_vzen --qc] [--dead_has_truth --cal_dead TAG --out_tag S]
"""
import argparse, json, os
import numpy as np
import pandas as pd
from evirest.evaluation.metrics import load_dump, conformal_q
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = "/root/sate"
AUX = os.path.join(ROOT, "data", "raw_modis_aux")
DB = [(1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 8, "5-8"), (9, 16, "9-16"), (17, 10 ** 6, ">16")]


def depth_bin(d):
    dist = np.rint(np.expm1(d["log_dist"])).astype(np.int64)
    return np.select([(dist >= a) & (dist <= b) for a, b, _ in DB], range(len(DB)), -1)


def aux_at(d, key, shift=0):
    """Per-entry auxiliary value (aux layer of the entry's chip at the entry's pixel; central crop offset 64)."""
    files = d["_chips"].file.values
    out = np.full(len(d["chip"]), -1, np.int64)
    for ci in np.unique(d["chip"]):
        f = os.path.join(AUX, files[ci])
        if not os.path.exists(f):
            continue
        a = np.load(f)[key].astype(np.int64)
        m = d["chip"] == ci
        out[m] = a[d["r"][m].astype(int) + 64, d["c"][m].astype(int) + 64] >> shift
    return out


def pick_one_per_group(g, rng):
    order = np.argsort(g, kind="stable")
    cnt = np.bincount(g)
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    ok = np.where(cnt > 0)[0]
    return order[start[ok] + (rng.random(len(ok)) * cnt[ok]).astype(int)]


def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    grid = np.quantile(np.r_[a, b], np.linspace(0, 1, 2001))
    return float(np.max(np.abs(np.searchsorted(a, grid, "right") / len(a) - np.searchsorted(b, grid, "right") / len(b))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--split", default="test")
    ap.add_argument("--cal", default="cal_aquapseudo")
    ap.add_argument("--heads", default="feat,feat_tta,evid_rm")
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--pseudo", default="aquapseudo")
    ap.add_argument("--dead", default="aquadead")
    ap.add_argument("--vzen", default="aqua_vzen")
    ap.add_argument("--no_qc", action="store_true")
    ap.add_argument("--dead_has_truth", action="store_true")
    ap.add_argument("--cal_dead", default="")
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--out_tag", default="")
    a = ap.parse_args()
    R = f"{ROOT}/runs/{a.run}"
    P = load_dump(f"{R}/dump_{a.split}_{a.pseudo}.npz")
    D = load_dump(f"{R}/dump_{a.split}_{a.dead}.npz")
    C = load_dump(f"{R}/dump_{a.cal}.npz")
    CD = load_dump(f"{R}/dump_{a.cal_dead}.npz") if a.cal_dead else None
    heads = [h for h in a.heads.split(",") if f"s_{h}" in P]
    for d in (P, D, C) + ((CD,) if CD is not None else ()):
        m = d["band"] == 0
        for k in list(d):
            if isinstance(d[k], np.ndarray) and d[k].shape[:1] == m.shape:
                d[k] = d[k][m]
        d["err"] = np.abs(d["xhat"] - d["x"]).astype(np.float64)
        d["dbin"] = depth_bin(d)
    for d in (P, D):
        d["vzen"] = aux_at(d, a.vzen)
        d["qc6"] = aux_at(d, "aqua_qc_500m", 22) & 0xF if not a.no_qc else np.zeros(len(d["x"]), np.int64)
        tiles = d["_chips"].tile.values
        d["tile"] = pd.factorize(tiles)[0][d["chip"]]
        d["tile_name"] = tiles[d["chip"]]
    out = dict(meta=dict(run=a.run, split=a.split, cal=a.cal, cal_dead=a.cal_dead, pseudo=a.pseudo, dead=a.dead,
                         heads=heads, n_pseudo=int(len(P["x"])), n_dead=int(len(D["x"])), n_cal=int(len(C["x"])),
                         dead_has_truth=a.dead_has_truth, vzen=a.vzen))
    # donor provenance (as evirest.data.dataset.ChipStore.pseudo_src: same location other chip, else same tile, else any)
    ch = P["_chips"]
    loc, tile, per = ch.group_id.values, ch.tile.values, ch.period.values
    has = ch.aqua_b6_fill.values > 0
    okc = np.where(has)[0]
    lev, same_period = [], 0
    for i in np.unique(P["chip"]):
        for L, c_ in enumerate((okc[(loc[okc] == loc[i]) & (okc != i)], okc[(tile[okc] == tile[i]) & (okc != i)], okc[okc != i])):
            if len(c_):
                lev.append(L)
                same_period += int(L == 0 and (per[c_] == per[i]).any())
                break
    lev = np.array(lev)
    out["donor_provenance"] = dict(n_chips=int(len(lev)), same_location_other_period=float(np.mean(lev == 0)),
                                   same_tile=float(np.mean(lev == 1)), any_chip=float(np.mean(lev == 2)),
                                   same_location_same_period_candidates=int(same_period))
    # 1. geometry
    out["depth_share"] = {lab: dict(pseudo=float(np.mean(P["dbin"] == i)), dead=float(np.mean(D["dbin"] == i)))
                          for i, (*_, lab) in enumerate(DB)}
    out["qc_dead_codes"] = {int(k): int(v) for k, v in zip(*np.unique(D["qc6"], return_counts=True))}
    out["qc_pseudo_codes"] = {int(k): int(v) for k, v in zip(*np.unique(P["qc6"], return_counts=True))}
    vz_ok = (P["vzen"] >= 0).all() and (D["vzen"] >= 0).all()
    if vz_ok:
        vq = np.quantile(np.r_[P["vzen"], D["vzen"]], [1 / 3, 2 / 3])
        for d in (P, D):
            d["vbin"] = np.digitize(d["vzen"], vq)
        out["vzen_tercile_edges_deg"] = (vq / 100).tolist()
        out["vzen_share"] = {int(i): dict(pseudo=float(np.mean(P["vbin"] == i)), dead=float(np.mean(D["vbin"] == i))) for i in range(3)}
        out["vzen_median_deg"] = dict(pseudo=float(np.median(P["vzen"]) / 100), dead=float(np.median(D["vzen"]) / 100))
    # 2. head inputs/outputs at targets
    feats = ["ev_audit_med", "ev_sdist", "ev_dis", "ev_var", "fail"] + [f"s_{h}" for h in heads]
    out["distributions"] = {k: dict(pseudo_q=np.quantile(P[k], [0.1, 0.5, 0.9]).tolist(),
                                    dead_q=np.quantile(D[k], [0.1, 0.5, 0.9]).tolist(), ks=ks(P[k], D[k]))
                            for k in feats if k in P}
    # 3./4. pseudo-dead calibration, strata and re-weighting
    cg = C["group"]
    res = {}
    for h in heads:
        qs = [conformal_q((C["err"] / C[f"s_{h}"])[pick_one_per_group(cg, np.random.default_rng(1000 + r))], 0.1)
              for r in range(a.draws)]
        ratio = P["err"] / P[f"s_{h}"]
        sdec = np.quantile(np.r_[P[f"s_{h}"], D[f"s_{h}"]], np.linspace(0, 1, 11)[1:-1])
        P["sbin"], D["sbin"] = np.digitize(P[f"s_{h}"], sdec), np.digitize(D[f"s_{h}"], sdec)
        rh = dict(q_deployed=float(qs[0]), q_draws_p05_p95=[float(np.percentile(qs, 5)), float(np.percentile(qs, 95))])
        for nm, q in (("deployed", qs[0]), ("draw_mean", None)):
            qq = [q] if q is not None else qs
            cov = np.mean([ratio <= x for x in qq], 0)
            r = dict(cov=float(cov.mean()), width=float(np.mean([2 * x * P[f"s_{h}"].mean() for x in qq])),
                     mae=float(P["err"].mean()))
            r["by_depth"] = {lab: dict(cov=float(cov[P["dbin"] == i].mean()), mae=float(P["err"][P["dbin"] == i].mean()),
                                       n=int((P["dbin"] == i).sum())) for i, (*_, lab) in enumerate(DB) if (P["dbin"] == i).any()}
            r["by_qc"] = {int(k): dict(cov=float(cov[P["qc6"] == k].mean()), mae=float(P["err"][P["qc6"] == k].mean()),
                                       n=int((P["qc6"] == k).sum())) for k in np.unique(P["qc6"])}
            strata = [("depth_x_scale", P["dbin"] * 10 + P["sbin"], D["dbin"] * 10 + D["sbin"])]
            if vz_ok:
                r["by_vzen"] = {int(i): dict(cov=float(cov[P["vbin"] == i].mean()), mae=float(P["err"][P["vbin"] == i].mean()))
                                for i in range(3)}
                strata.append(("depth_x_vzen", P["dbin"] * 3 + P["vbin"], D["dbin"] * 3 + D["vbin"]))
            for sname, kp, kd in strata:
                ks_ = np.unique(np.r_[kp, kd])
                pw = pd.Series(1.0, index=kd).groupby(level=0).sum().reindex(ks_, fill_value=0) / len(kd)
                cp = pd.Series(cov, index=kp).groupby(level=0).mean().reindex(ks_)
                wp = pd.Series(2 * np.mean(qq) * P[f"s_{h}"], index=kp).groupby(level=0).mean().reindex(ks_)
                miss = float(pw[cp.isna()].sum())  # dead mass in strata without pseudo targets
                ok = ~cp.isna()
                r[f"reweighted_{sname}"] = dict(cov=float((pw[ok] * cp[ok]).sum() / pw[ok].sum()),
                                                width=float((pw[ok] * wp[ok]).sum() / pw[ok].sum()),
                                                dead_mass_without_support=miss)
            rh[nm] = r
        rh["dead_width_deployed"] = float(np.mean(2 * qs[0] * D[f"s_{h}"]))
        # ---- re-weighting diagnostics, tile bootstrap, inflation sensitivity (deployed calibrator, depth x scale)
        q0 = qs[0]
        kp, kd = P["dbin"] * 10 + P["sbin"], D["dbin"] * 10 + D["sbin"]
        ks_ = np.unique(np.r_[kp, kd])
        npk = pd.Series(1, index=kp).groupby(level=0).sum().reindex(ks_, fill_value=0)
        ndk = pd.Series(1, index=kd).groupby(level=0).sum().reindex(ks_, fill_value=0)
        sup = npk > 0
        wst = (ndk / ndk.sum()) / (npk / npk.sum()).where(sup)  # importance weight per pseudo entry's stratum
        w_e = wst.reindex(kp).values
        ess = float(w_e.sum() ** 2 / (w_e ** 2).sum())
        rh["reweight_diagnostics"] = dict(n_strata=int(len(ks_)), n_strata_with_dead=int((ndk > 0).sum()),
                                          dead_mass_without_support=float(ndk[~sup].sum() / ndk.sum()),
                                          min_pseudo_n_in_dead_strata=int(npk[(ndk > 0) & sup].min()),
                                          strata_dead_mass_with_pseudo_n_lt_100=float(ndk[(ndk > 0) & (npk < 100)].sum() / ndk.sum()),
                                          max_weight=float(np.nanmax(wst.values)), ess=ess, ess_fraction=ess / len(w_e))

        def rew_cov(covv, wts=None):
            cp_ = pd.Series(covv, index=kp).groupby(level=0).mean().reindex(ks_)
            pw_ = (ndk if wts is None else wts).astype(float)
            ok_ = ~cp_.isna() & (pw_ > 0)
            return float((pw_[ok_] * cp_[ok_]).sum() / pw_[ok_].sum())
        infl = {}
        for k in (1.0, 1.05, 1.1, 1.2, 1.3, 1.5):
            infl[str(k)] = rew_cov(k * ratio <= q0)
        kstar = {}
        for target in (0.85, 0.80):
            lo_, hi_ = 1.0, 5.0
            if rew_cov(lo_ * ratio <= q0) <= target:
                kstar[str(target)] = 1.0
                continue
            for _ in range(40):
                mid = 0.5 * (lo_ + hi_)
                lo_, hi_ = (mid, hi_) if rew_cov(mid * ratio <= q0) > target else (lo_, mid)
            kstar[str(target)] = 0.5 * (lo_ + hi_)
        rh["inflation_sensitivity"] = dict(reweighted_cov_by_k=infl, k_at_cov=kstar)
        # whole-tile bootstrap (tiles resampled jointly for pseudo and dead targets)
        utile = np.unique(np.r_[P["tile_name"], D["tile_name"]])
        tp = np.searchsorted(utile, P["tile_name"])
        td = np.searchsorted(utile, D["tile_name"])
        covp = ratio <= q0
        brng = np.random.default_rng(77)
        bs = {"pseudo": [], "reweighted": [], "dead_actual": []}
        unsup = []  # dead mass in strata without pseudo support, per draw (those strata are dropped and the rest renormalized)
        derr = (D["err"] / D[f"s_{h}"]) if a.dead_has_truth else None
        sp_, sd_ = np.searchsorted(ks_, kp), np.searchsorted(ks_, kd)  # stratum index per entry
        nK, nT = len(ks_), len(utile)
        # per (tile, stratum) sums, so each bootstrap draw is a few small matrix-vector products
        Np = np.bincount(tp * nK + sp_, minlength=nT * nK).reshape(nT, nK).astype(float)
        Cp = np.bincount(tp * nK + sp_, weights=covp, minlength=nT * nK).reshape(nT, nK)
        Nd = np.bincount(td * nK + sd_, minlength=nT * nK).reshape(nT, nK).astype(float)
        Ca = np.bincount(td, weights=(derr <= q0), minlength=nT) if derr is not None else None
        for _ in range(a.nboot):
            wt = np.bincount(brng.integers(0, nT, nT), minlength=nT).astype(float)
            npb, cpb, ndb = wt @ Np, wt @ Cp, wt @ Nd
            bs["pseudo"].append(float(cpb.sum() / npb.sum()))
            okb = (npb > 0) & (ndb > 0)
            unsup.append(float(ndb[(npb == 0) & (ndb > 0)].sum() / ndb.sum()))
            bs["reweighted"].append(float((ndb[okb] * cpb[okb] / npb[okb]).sum() / ndb[okb].sum()))
            if Ca is not None:
                bs["dead_actual"].append(float((wt @ Ca) / (wt @ Nd.sum(1))))
        rh["tile_bootstrap"] = {k: dict(p025=float(np.percentile(v, 2.5)), p975=float(np.percentile(v, 97.5)))
                                for k, v in bs.items() if v}
        rh["tile_bootstrap"]["n_tiles"] = int(len(utile))
        rh["tile_bootstrap"]["n_draws"] = int(a.nboot)
        rh["tile_bootstrap"]["unsupported_dead_mass"] = dict(share_of_draws_gt0=float(np.mean(np.array(unsup) > 0)),
                                                             max=float(np.max(unsup)), mean=float(np.mean(unsup)))
        if bs["dead_actual"]:  # paired (same tile draw) intervals for the transport error
            for nm in ("reweighted", "pseudo"):
                dif = np.array(bs[nm]) - np.array(bs["dead_actual"])
                rh["tile_bootstrap"][f"{nm}_minus_actual"] = dict(p025=float(np.percentile(dif, 2.5)),
                                                                  p975=float(np.percentile(dif, 97.5)))
        if a.dead_has_truth:  # transport simulation: actual coverage of the dead construction
            dr = D["err"] / D[f"s_{h}"]
            act = dict(deployed=dict(cov=float(np.mean(dr <= q0)), mae=float(D["err"].mean())),
                       draw_mean=dict(cov=float(np.mean([np.mean(dr <= x) for x in qs]))))
            act["by_depth"] = {lab: float(np.mean(dr[D["dbin"] == i] <= q0)) for i, (*_, lab) in enumerate(DB) if (D["dbin"] == i).any()}
            if CD is not None:
                qd_ = [conformal_q((CD["err"] / CD[f"s_{h}"])[pick_one_per_group(CD["group"], np.random.default_rng(1000 + r))], 0.1)
                       for r in range(a.draws)]
                act["dead_calibrated"] = dict(q_deployed=float(qd_[0]), cov_deployed=float(np.mean(dr <= qd_[0])),
                                              cov_draw_mean=float(np.mean([np.mean(dr <= x) for x in qd_])))
            act["reweighted_estimate_minus_actual"] = rh["deployed"]["reweighted_depth_x_scale"]["cov"] - act["deployed"]["cov"]
            ed = np.array([rew_cov(ratio <= x) - np.mean(dr <= x) for x in qs])  # same, for every calibration draw
            pdm = np.array([np.mean(ratio <= x) - np.mean(dr <= x) for x in qs])
            act["estimate_minus_actual_over_cal_draws"] = dict(mean=float(ed.mean()), p05=float(np.percentile(ed, 5)),
                                                               p95=float(np.percentile(ed, 95)), max_abs=float(np.abs(ed).max()))
            act["pseudo_minus_actual_over_cal_draws"] = dict(mean=float(pdm.mean()), p05=float(np.percentile(pdm, 5)),
                                                             p95=float(np.percentile(pdm, 95)))
            act["pseudo_minus_actual"] = rh["deployed"]["cov"] - act["deployed"]["cov"]
            rh["dead_actual"] = act
        res[h] = rh
        print(h, "pseudo cov", round(rh["deployed"]["cov"], 3), "reweighted",
              {k: round(v["cov"], 3) for k, v in rh["deployed"].items() if k.startswith("reweighted")},
              "by_qc", {k: (round(v["cov"], 3), round(1e3 * v["mae"], 2)) for k, v in rh["deployed"]["by_qc"].items()}, flush=True)
    out["coverage"] = res
    print("depth share", {k: (round(v["pseudo"], 3), round(v["dead"], 3)) for k, v in out["depth_share"].items()})
    print("KS", {k: round(v["ks"], 3) for k, v in out["distributions"].items()})
    fn = f"{R}/deadcheck_{a.split}{a.out_tag}.json"
    json.dump(out, open(fn, "w"), indent=1)
    print("wrote", fn)


if __name__ == "__main__":
    main()
