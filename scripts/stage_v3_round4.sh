#!/bin/bash
# Internal review round 4 (protocol §1.4g). No computational module changes (6e543dab1215).
#   R4-1 frozen raw-score specification fitted on the dev split (fit_raw_spec.py; dev dumps ev3*_raw_dump_dev, submitted
#        separately), used unchanged for calibration (conformal_detail --raw_spec) and ranking (spatial_boot /
#        modis_tileboot --raw_spec); new scores raw_audit and raw_fit.
#   R4-4 transport checks with paired tile intervals (modis_deadcheck.py); R4-5 eligibility check.
#   Then the WHOLE analysis layer again (analysis code and lineage recorder changed): ANALYSIS_ONLY stage_v3_eval.sh,
#   the round-3 analyses, figures.
# usage: bash scripts/stage_v3_round4.sh
set -e
cd /root/sate
Q="python3 tools/gpuq.py submit"
cpu() { local n=$1 p=$2 a=$3; shift 3; $Q $n --prio $p --cpu ${a:+--after $a} -- "$@"; }
CD="python3 scripts/conformal_detail.py"
RAWH=feat,feat_tta,evid,feat_rm,rm,evid_rm,raw_dis,raw_var,raw_audit,raw_rm,raw_fit
RAWC=feat,feat_tta,evid,feat_rm,rm,raw_dis,raw_var,raw_audit,raw_rm,raw_fit
echo "ev3" > queue/hold.txt  # hold every ev3* job while the batch is submitted (dependency order)
trap ': > queue/hold.txt' EXIT

# ---------------- R4-1 frozen raw-score specifications (dev split)
cpu ev3_raw_spec 9 ev3_raw_dump_dev python3 scripts/fit_raw_spec.py ev3_raw dev_primary
for M in mod mod_b6 aq; do
  cpu ev3_${M}_raw_spec 9 ev3_${M}_raw_dump_dev env EVIREST_SENSOR=modis_aqua python3 scripts/fit_raw_spec.py ev3_${M}_raw dev_aquapseudo
done
# S2 raw-score calibration and ranking (ev3_raw dumps)
for T in test_primary test_stress test_block2d; do
  cpu ev3_raw_cd_$T 8 ev3_raw_spec $CD ev3_raw cal_primary $T --heads $RAWH --raw_spec dev_primary
  cpu ev3_raw_sb_$T 8 ev3_raw_spec python3 scripts/spatial_boot.py ev3_raw $T --main evid_rm --comp $RAWC --nboot_strata 200 \
    --raw_spec dev_primary
done
cpu ev3_raw_determinism 8 "" python3 scripts/determinism_check.py ev3 ev3_raw cal_primary test_primary test_stress test_block2d
# MODIS raw-score calibration and ranking (pseudo-dead geometry on the genuine Aqua product)
for M in mod mod_b6 aq; do
  EV=ev3_${M}_raw
  cpu ${EV}_cd 8 ${EV}_spec env EVIREST_SENSOR=modis_aqua $CD $EV cal_aquapseudo test_aquapseudo --heads $RAWH --groups none \
    --raw_spec dev_aquapseudo
  cpu ${EV}_tb 8 ${EV}_spec env EVIREST_SENSOR=modis_aqua python3 scripts/modis_tileboot.py $EV test_aquapseudo \
    --comp feat,feat_tta,evid,feat_rm,rm --raw --raw_spec dev_aquapseudo
done

# ---------------- R4-4 transport simulation on intact Terra b6 (paired tile intervals; 1000 tile draws)
for M in mod_b6 aq; do
  EV=ev3_$M
  if [ $M = aq ]; then DEAD=tdead; CDEAD=cal_tdead; else DEAD=aquab6; CDEAD=cal_aquab6; fi
  cpu ${EV}_tsim_check 8 "" env EVIREST_SENSOR=modis python3 scripts/modis_deadcheck.py $EV --split test --pseudo tpseudo \
    --dead $DEAD --cal cal_tpseudo --cal_dead $CDEAD --vzen terra_vzen --no_qc --dead_has_truth --out_tag _tsim
done

# ---------------- R4-5 eligibility; defect provenance (lineage)
cpu ev3_elig 7 "" python3 scripts/elig_check.py ev3 test_primary geo_primary test_stress test_block2d test_stripes_w32
cpu ev3_fill_provenance 7 "" python3 scripts/modis_fill_provenance.py

# ---------------- every v3 analysis again (new analysis code + lineage recorder); dumps and timing measurements untouched
ANALYSIS_ONLY=1 SKIP="ev3_an_test_stripes_w64" bash scripts/stage_v3_eval.sh all
python3 - <<'PY'  # figures: v3 figures (same command as before) and the round-3/4 figures, after their sources
import json, subprocess
j = json.load(open("queue/done/ev3_figs.json"))
subprocess.run(["python3", "tools/gpuq.py", "submit", "ev3_figs", "--prio", str(j["prio"]), "--cpu", "--after", ",".join(j["after"]),
                "--", *j["cmd"]], check=True)
after = ["ev3_raw_sb_test_primary", "ev3_raw_sb_test_stress", "ev3_raw_cd_test_stress", "ev3_raw_cd_test_block2d",
         "ev3_mod_raw_tb", "ev3_mod_b6_raw_tb", "ev3_aq_raw_tb", "ev3_mod_b6_tsim_check", "ev3_aq_tsim_check"]
subprocess.run(["python3", "tools/gpuq.py", "submit", "ev3_figs_r3", "--prio", "6", "--cpu", "--after", ",".join(after), "--",
                "python3", "-c", "import sys; sys.path.insert(0, 'scripts'); import figures; figures.fig_value(); "
                "figures.fig_value_modis(); figures.fig_transport()"], check=True)
PY
echo "round-4 batch submitted"
