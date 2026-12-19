#!/bin/bash
# Landsat-7 replication: dumps + analyses. usage: stage3_l7.sh EVALNAME POINT HEADS VARIANTS RANK [AFTER]
set -e
cd /root/sate
EV=$1; POINT=$2; HEADS=$3; VARS=$4; RANK=$5; AFTER=${6:-$HEADS}
Q="python3 tools/gpuq.py submit"; P="--prio ${PRIO:-0}"
E="env EVIREST_SENSOR=l7"
COMMON="--out $EV --point $POINT --heads $HEADS --variants $VARS --rank $RANK"
for SPLIT in cal test geo; do
  # (1) known-target synthetic (PRIMARY masks on SWIR)
  $Q ${EV}_dump_$SPLIT $P --gpu-mem 12000 --after $AFTER -- $E python3 scripts/eval_dump.py $COMMON --split $SPLIT --reps 2
  # (2) real SLC-off geometry transferred to SWIR only, and to all bands (stress)
  $Q ${EV}_dump_${SPLIT}_slc $P --gpu-mem 12000 --after $AFTER -- $E python3 scripts/eval_dump.py $COMMON --split $SPLIT --reps 1 --real_mask swir --tag ${SPLIT}_slc
  $Q ${EV}_dump_${SPLIT}_slcall $P --gpu-mem 12000 --after $AFTER -- $E python3 scripts/eval_dump.py $COMMON --split $SPLIT --reps 1 --real_mask allband --tag ${SPLIT}_slcall
done
for T in test geo; do
  $Q ${EV}_an_$T $P --cpu --after ${EV}_dump_cal,${EV}_dump_$T -- $E python3 scripts/analyze.py --run $EV --test ${T}_primary --cal cal_primary --main ${MAIN:-evid_rm}
  # frozen primary calibrator applied to real-pattern gaps (shift), and real-pattern-calibrated (adaptation)
  $Q ${EV}_an_${T}_slc $P --cpu --after ${EV}_dump_cal,${EV}_dump_${T}_slc -- $E python3 scripts/analyze.py --run $EV --test ${T}_slc --cal cal_primary --main ${MAIN:-evid_rm} --out report_${T}_slc_frozencal
  $Q ${EV}_an_${T}_slc_adapt $P --cpu --after ${EV}_dump_cal_slc,${EV}_dump_${T}_slc -- $E python3 scripts/analyze.py --run $EV --test ${T}_slc --cal cal_slc --main ${MAIN:-evid_rm} --out report_${T}_slc_slccal
  $Q ${EV}_an_${T}_slcall $P --cpu --after ${EV}_dump_cal,${EV}_dump_${T}_slcall -- $E python3 scripts/analyze.py --run $EV --test ${T}_slcall --cal cal_primary --main ${MAIN:-evid_rm} --out report_${T}_slcall_frozencal
done
