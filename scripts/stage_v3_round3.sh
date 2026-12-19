#!/bin/bash
# Internal review round 3: new dumps and analyses, then a full analysis-only rerun of the v3 stage so
# that every table source carries a lineage sidecar. No computational module changes (code version 6e543dab1215).
#   G1 ev3_raw: S2 re-dumps (identical masks) storing the raw re-mask audit -> calibrated untrained scores (T11) and a
#      determinism check against ev3.
#   G2 ev3_{mod,mod_b6,aq}_raw: MODIS pseudo-dead re-dumps with raw re-mask fields (T11b).
#   G3 transport simulation on intact Terra b6 (T2f): pseudo construction (--terra_pseudo) and dead construction
#      (--real_mask swir1) for pmod_b6 (dead construction = existing *_aquab6 dumps) and pmod_aq.
#   C  analyses of G1-G3, defect provenance, then ANALYSIS_ONLY rerun of scripts/stage_v3_eval.sh and the figures.
# usage: bash scripts/stage_v3_round3.sh
set -e
cd /root/sate
Q="python3 tools/gpuq.py submit"
gpu() { local n=$1 p=$2 m=$3 a=$4; shift 4; $Q $n --prio $p --gpu-mem $m ${a:+--after $a} -- "$@"; }
cpu() { local n=$1 p=$2 a=$3; shift 3; $Q $n --prio $p --cpu ${a:+--after $a} -- "$@"; }
ED="python3 scripts/eval_dump.py"
CD="python3 scripts/conformal_detail.py"
RAWH=feat,feat_tta,evid,feat_rm,rm,evid_rm,raw_dis,raw_var,raw_rm
echo "ev3" > queue/hold.txt  # hold every ev3* job while the batch is submitted (dependency order)
trap ': > queue/hold.txt' EXIT

# ---------------- G1: S2 raw re-dumps
C="--out ev3_raw --point plong_s0 --heads fh3_main,fh3_rm,fh3_tta --variants feat,feat_tta,evid,feat_rm,rm,evid_rm --rank 5"
gpu ev3_raw_dump_cal 8 16000 "" $ED $C --split cal --reps 2
gpu ev3_raw_dump_test 8 16000 "" $ED $C --split test --reps 2
gpu ev3_raw_dump_test_stress 8 16000 "" $ED $C --split test --reps 1 --spec stress --tag test_stress
gpu ev3_raw_dump_test_block2d 8 16000 "" $ED $C --split test --reps 1 --spec stress --family block2d --tag test_block2d
for T in test_primary test_stress test_block2d; do
  DT=ev3_raw_dump_${T%_primary}
  cpu ev3_raw_cd_$T 8 ev3_raw_dump_cal,$DT $CD ev3_raw cal_primary $T --heads $RAWH
  cpu ev3_raw_sb_$T 8 ev3_raw_dump_cal,$DT python3 scripts/spatial_boot.py ev3_raw $T --main evid_rm --comp feat,feat_tta,evid,feat_rm,rm,raw_dis,raw_var,raw_rm --nboot_strata 200 --cal cal_primary
done
cpu ev3_raw_determinism 8 ev3_raw_dump_cal,ev3_raw_dump_test,ev3_raw_dump_test_stress,ev3_raw_dump_test_block2d \
  python3 scripts/determinism_check.py ev3 ev3_raw cal_primary test_primary test_stress test_block2d

# ---------------- G2: MODIS raw re-dumps (pseudo-dead geometry on the genuine Aqua product)
for M in mod mod_b6 aq; do
  P=$( [ $M = mod ] && echo pmod_s0 || ( [ $M = mod_b6 ] && echo pmod_b6 || echo pmod_aq ) )
  EV=ev3_${M}_raw
  C="--out $EV --point $P --heads fh3_$M --variants feat,feat_tta,evid,feat_rm,rm,evid_rm --rank 5"
  for SPLIT in cal test; do
    gpu ${EV}_dump_$SPLIT 9 12000 "" env EVIREST_GPU_STORE=1 EVIREST_SENSOR=modis_aqua $ED $C --split $SPLIT --reps 2 --real_mask pseudo --tag ${SPLIT}_aquapseudo
  done
  A=${EV}_dump_cal,${EV}_dump_test
  cpu ${EV}_cd 8 $A env EVIREST_SENSOR=modis_aqua $CD $EV cal_aquapseudo test_aquapseudo --heads $RAWH --groups none
  cpu ${EV}_tb 8 $A env EVIREST_SENSOR=modis_aqua python3 scripts/modis_tileboot.py $EV test_aquapseudo --comp feat,feat_tta,evid,feat_rm,rm --raw --cal cal_aquapseudo
done

# ---------------- G3: transport simulation on intact Terra b6
for M in mod_b6 aq; do
  P=$( [ $M = mod_b6 ] && echo pmod_b6 || echo pmod_aq )
  EV=ev3_$M
  C="--out $EV --point $P --heads fh3_$M --variants feat,feat_tta,evid_rm --rank 5"
  for SPLIT in cal test; do
    gpu ${EV}_tsim_${SPLIT}_pseudo 9 12000 "" env EVIREST_GPU_STORE=1 EVIREST_SENSOR=modis $ED $C --split $SPLIT --reps 2 --terra_pseudo --tag ${SPLIT}_tpseudo
    if [ $M = aq ]; then
      gpu ${EV}_tsim_${SPLIT}_dead 9 12000 "" env EVIREST_GPU_STORE=1 EVIREST_SENSOR=modis $ED $C --split $SPLIT --reps 1 --real_mask swir1 --tag ${SPLIT}_tdead
    fi
  done
  if [ $M = aq ]; then DEAD=tdead; CDEAD=cal_tdead; DJ=${EV}_tsim_cal_dead,${EV}_tsim_test_dead; else DEAD=aquab6; CDEAD=cal_aquab6; DJ=""; fi
  cpu ${EV}_tsim_check 8 ${EV}_tsim_cal_pseudo,${EV}_tsim_test_pseudo${DJ:+,$DJ} env EVIREST_SENSOR=modis python3 scripts/modis_deadcheck.py $EV \
    --split test --pseudo tpseudo --dead $DEAD --cal cal_tpseudo --cal_dead $CDEAD --vzen terra_vzen --no_qc --dead_has_truth --out_tag _tsim
done

# ---------------- defect provenance (was run by hand; now with lineage)
cpu ev3_fill_provenance 7 "" python3 scripts/modis_fill_provenance.py

# ---------------- every v3 analysis again (current analysis code, lineage sidecars); dumps untouched
ANALYSIS_ONLY=1 SKIP="ev3_an_test_stripes_w64" bash scripts/stage_v3_eval.sh all
python3 - <<'PY'  # figures: same command as the original ev3_figs job, resubmitted after the regenerated analyses
import json, subprocess
j = json.load(open("queue/done/ev3_figs.json"))
subprocess.run(["python3", "tools/gpuq.py", "submit", "ev3_figs", "--prio", str(j["prio"]), "--cpu", "--after", ",".join(j["after"]),
                "--", *j["cmd"]], check=True)
PY
echo "round-3 batch submitted"
