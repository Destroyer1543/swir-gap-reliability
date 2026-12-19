#!/bin/bash
# MODIS (review R1): Terra-trained U-Net + heads; Terra known-target, Terra with real Aqua b6 dead-detector geometry,
# genuine Aqua product (synthetic gaps on working detectors), Aqua dead pixels vs Terra b6 (cross-satellite check).
# usage: stage_modis.sh EV POINT HEADS VARIANTS RANK AFTER
set -e
cd /root/sate
EV=$1; POINT=$2; HEADS=$3; VARS=$4; RANK=$5; AFTER=$6
Q="python3 tools/gpuq.py submit"; P="--prio ${PRIO:-6}"
COMMON="--out $EV --point $POINT --heads $HEADS --variants $VARS --rank $RANK"
for SPLIT in cal test geo; do
  $Q ${EV}_dump_$SPLIT $P --gpu-mem 12000 --after $AFTER -- env EVIREST_GPU_STORE=1 EVIREST_SENSOR=modis python3 scripts/eval_dump.py $COMMON --split $SPLIT --reps 2
  $Q ${EV}_dump_${SPLIT}_aquab6 $P --gpu-mem 12000 --after $AFTER -- env EVIREST_GPU_STORE=1 EVIREST_SENSOR=modis python3 scripts/eval_dump.py $COMMON --split $SPLIT --reps 1 --real_mask swir1 --tag ${SPLIT}_aquab6
  $Q ${EV}_dump_${SPLIT}_aquaprod $P --gpu-mem 12000 --after $AFTER -- env EVIREST_GPU_STORE=1 EVIREST_SENSOR=modis_aqua python3 scripts/eval_dump.py $COMMON --split $SPLIT --reps 2 --tag ${SPLIT}_aquaprod
  $Q ${EV}_dump_${SPLIT}_aquadead $P --gpu-mem 12000 --after $AFTER -- env EVIREST_GPU_STORE=1 EVIREST_SENSOR=modis_aquax python3 scripts/eval_dump.py $COMMON --split $SPLIT --reps 1 --real_mask swir1 --tag ${SPLIT}_aquadead
done
for T in test geo; do
  $Q ${EV}_an_$T $P --cpu --after ${EV}_dump_cal,${EV}_dump_$T -- python3 scripts/analyze.py --run $EV --test ${T}_primary --cal cal_primary --main evid_rm
  $Q ${EV}_an_${T}_aquab6 $P --cpu --after ${EV}_dump_cal,${EV}_dump_${T}_aquab6 -- python3 scripts/analyze.py --run $EV --test ${T}_aquab6 --cal cal_primary --main evid_rm --out report_${T}_aquab6_frozencal
  $Q ${EV}_an_${T}_aquab6_adapt $P --cpu --after ${EV}_dump_cal_aquab6,${EV}_dump_${T}_aquab6 -- python3 scripts/analyze.py --run $EV --test ${T}_aquab6 --cal cal_aquab6 --main evid_rm --out report_${T}_aquab6_b6cal
  $Q ${EV}_an_${T}_aquaprod $P --cpu --after ${EV}_dump_cal_aquaprod,${EV}_dump_${T}_aquaprod -- python3 scripts/analyze.py --run $EV --test ${T}_aquaprod --cal cal_aquaprod --main evid_rm
  $Q ${EV}_an_${T}_aquadead $P --cpu --after ${EV}_dump_cal_aquaprod,${EV}_dump_${T}_aquadead -- python3 scripts/analyze.py --run $EV --test ${T}_aquadead --cal cal_aquaprod --main evid_rm --out report_${T}_aquadead_prodcal
done
