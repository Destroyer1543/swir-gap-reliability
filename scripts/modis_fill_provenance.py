"""Provenance of the Aqua MODIS band-6 defect in MYD09A1 (review round 2, M1e).

Over all stored cal/test/geo chips: band-6 4-bit QC (sur_refl_qc_500m bits 22-25; 0000 ideal, 0111 noisy detector,
1000 dead detector) at fill vs non-fill b6 pixels among state-QA-valid pixels with valid other bands; fill and QC of
the other Aqua bands; Terra b6 fill; spatial structure of the fill (neighbour conditional probabilities).
Output: runs/ev3_aq/fill_provenance.json
"""
import glob, json, os
import numpy as np
import pandas as pd
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = "/root/sate"
RAW, AUX = f"{ROOT}/data/raw_modis", f"{ROOT}/data/raw_modis_aux"
FILL = -28672
BAND_BITS = {f"b{n}": 2 + 4 * (n - 1) for n in range(1, 8)}
ORDER = ["b3", "b4", "b1", "b5", "b2", "b6", "b7"]  # stored band order


def main():
    files = sorted(os.path.basename(f) for f in glob.glob(f"{AUX}/*.npz"))
    qc_fill, qc_work = np.zeros(16, np.int64), np.zeros(16, np.int64)
    other_fill = {b: 0 for b in ORDER}
    other_qc_bad = {b: 0 for b in ORDER}
    n_valid = n_fill = terra_b6_fill = 0
    nb_h = nb_v = nb_d = 0  # fill | fill-neighbour counts (horizontal, vertical) and fill pixels with a neighbour
    per_chip = []
    for f in files:
        z, x = np.load(f"{RAW}/{f}"), np.load(f"{AUX}/{f}")
        A, T = z["aqua"], z["terra"]
        va, P = z["valid_aqua"], z["aqua_b6_fill"]
        qc = x["aqua_qc_500m"].astype(np.int64)
        q6 = (qc >> BAND_BITS["b6"]) & 0xF
        qc_fill += np.bincount(q6[P], minlength=16)
        qc_work += np.bincount(q6[va & ~P], minlength=16)
        n_valid += int(va.sum()); n_fill += int(P.sum())
        terra_b6_fill += int(((T[5] == FILL) & z["valid_terra"]).sum())
        for i, b in enumerate(ORDER):
            if b == "b6":
                continue
            other_fill[b] += int(((A[i] == FILL) & va).sum())
            other_qc_bad[b] += int((((qc >> BAND_BITS[b]) & 0xF)[va] >= 7).sum())
        nb_h += int((P[:, 1:] & P[:, :-1]).sum()); nb_v += int((P[1:] & P[:-1]).sum()); nb_d += int(P[:, 1:].sum())
        per_chip.append(dict(file=f, fill=float(P.sum() / max(va.sum(), 1)), noisy=float((q6[va & ~P] == 7).mean()) if (va & ~P).any() else np.nan,
                             vzen_med_dead=float(np.median(x["aqua_vzen"][P]) / 100) if P.any() else np.nan,
                             vzen_med_work=float(np.median(x["aqua_vzen"][va & ~P]) / 100) if (va & ~P).any() else np.nan))
    pc = pd.DataFrame(per_chip)
    out = dict(n_chips=len(files), n_valid_pixels=n_valid, fill_share_of_valid=n_fill / n_valid,
               b6_qc_at_fill={int(k): int(v) for k, v in enumerate(qc_fill) if v},
               b6_qc_at_working={int(k): int(v) for k, v in enumerate(qc_work) if v},
               share_fill_flagged_dead=float(qc_fill[8] / qc_fill.sum()),
               share_working_flagged_noisy=float(qc_work[7] / qc_work.sum()),
               share_working_ideal=float(qc_work[0] / qc_work.sum()),
               other_aqua_band_fill_share={b: v / n_valid for b, v in other_fill.items() if b != "b6"},
               other_aqua_band_qc_ge7_share={b: v / n_valid for b, v in other_qc_bad.items() if b != "b6"},
               terra_b6_fill_share=terra_b6_fill / n_valid,
               p_fill_given_left_fill=nb_h / max(nb_d, 1), p_fill_given_up_fill=nb_v / max(nb_d, 1),
               chip_fill_share_quantiles=pc.fill.quantile([0.05, 0.5, 0.95]).tolist(),
               chip_noisy_share_quantiles=pc.noisy.quantile([0.05, 0.5, 0.95]).tolist(),
               vzen_median_dead_vs_working_deg=[float(pc.vzen_med_dead.median()), float(pc.vzen_med_work.median())])
    print(json.dumps(out, indent=1))
    os.makedirs(f"{ROOT}/runs/ev3_aq", exist_ok=True)
    json.dump(out, open(f"{ROOT}/runs/ev3_aq/fill_provenance.json", "w"), indent=1)


if __name__ == "__main__":
    main()
