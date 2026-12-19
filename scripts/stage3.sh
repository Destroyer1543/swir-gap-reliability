#!/bin/bash
# Submit evaluation dumps + analyses for one frozen point model + scale-head run.
# usage: stage3.sh EVALNAME POINT ENS HEADS VARIANTS RANK [AFTER]
set -e
cd /root/sate
EV=$1; POINT=$2; ENS=$3; HEADS=$4; VARS=$5; RANK=$6; AFTER=${7:-$HEADS}
Q="python3 tools/gpuq.py submit"; P="--prio ${PRIO:-0}"
COMMON="--out $EV --point $POINT --heads $HEADS --variants $VARS --rank $RANK"
[ -n "$ENS" ] && COMMON="$COMMON --ens $ENS"
# primary mixture on all evaluation splits (2 mask reps per chip)
for SPLIT in cal test geo dev; do
  $Q ${EV}_dump_$SPLIT $P --gpu-mem 14000 --after $AFTER -- python3 scripts/eval_dump.py $COMMON --split $SPLIT --reps 2
done
# stress severities (frozen primary calibrator), test + geo
for SPLIT in test geo; do
  $Q ${EV}_dump_${SPLIT}_stress $P --gpu-mem 14000 --after $AFTER -- python3 scripts/eval_dump.py $COMMON --split $SPLIT --reps 1 --spec stress --tag ${SPLIT}_stress
done
# analyses
$Q ${EV}_an_test $P --cpu --after ${EV}_dump_cal,${EV}_dump_test -- python3 scripts/analyze.py --run $EV --test test_primary --cal cal_primary --main ${MAIN:-evid_rm}
$Q ${EV}_an_geo $P --cpu --after ${EV}_dump_cal,${EV}_dump_geo -- python3 scripts/analyze.py --run $EV --test geo_primary --cal cal_primary --main ${MAIN:-evid_rm}
$Q ${EV}_an_dev $P --cpu --after ${EV}_dump_cal,${EV}_dump_dev -- python3 scripts/analyze.py --run $EV --test dev_primary --cal cal_primary --main ${MAIN:-evid_rm}
$Q ${EV}_an_test_stress $P --cpu --after ${EV}_dump_cal,${EV}_dump_test_stress -- python3 scripts/analyze.py --run $EV --test test_stress --cal cal_primary --main ${MAIN:-evid_rm}
$Q ${EV}_an_geo_stress $P --cpu --after ${EV}_dump_cal,${EV}_dump_geo_stress -- python3 scripts/analyze.py --run $EV --test geo_stress --cal cal_primary --main ${MAIN:-evid_rm}
$Q ${EV}_strata_test $P --cpu --after ${EV}_dump_test -- python3 scripts/strata.py --run $EV --test test_primary
