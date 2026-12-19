#!/bin/bash
# Falsification / robustness dumps for a final evaluation run (S2).
# usage: stage4.sh EVALNAME POINT ENS HEADS VARIANTS RANK [AFTER]
set -e
cd /root/sate
EV=$1; POINT=$2; ENS=$3; HEADS=$4; VARS=$5; RANK=$6; AFTER=${7:-$HEADS}
Q="python3 tools/gpuq.py submit"; P="--prio ${PRIO:-0}"
COMMON="--out $EV --point $POINT --heads $HEADS --variants $VARS --rank $RANK"
[ -n "$ENS" ] && COMMON="$COMMON --ens $ENS"
# evidence shuffle control (permute evidence maps among batch items with identical mask spec)
for W in 2 8; do
  $Q ${EV}_shuf_w$W $P --gpu-mem 12000 --after $AFTER -- python3 scripts/eval_dump.py $COMMON --split test --reps 1 --family stripes --width $W --tag test_stripes_w${W}_shuffle --shuffle_evid
done
# balanced sweep (fixed family/width, all band sets) on test
for F in stripes bursts; do for W in 1 2 4 8 16 32 64; do
  [ "$F" = bursts ] && [ $W -gt 32 ] && continue
  SPEC=primary; [ $W -gt 8 ] && SPEC=stress
  $Q ${EV}_sw_${F}_w$W $P --gpu-mem 12000 --after $AFTER -- python3 scripts/eval_dump.py $COMMON --split test --reps 1 --spec $SPEC --family $F --width $W --tag test_${F}_w$W
done; done
$Q ${EV}_sw_isolated $P --gpu-mem 12000 --after $AFTER -- python3 scripts/eval_dump.py $COMMON --split test --reps 1 --family isolated --tag test_isolated
$Q ${EV}_sw_block2d $P --gpu-mem 12000 --after $AFTER -- python3 scripts/eval_dump.py $COMMON --split test --reps 1 --spec stress --family block2d --tag test_block2d
$Q ${EV}_sw_wholeband $P --gpu-mem 12000 --after $AFTER -- python3 scripts/eval_dump.py $COMMON --split test --reps 1 --spec stress --family wholeband --tag test_wholeband
# evidence removal: guidance bands made unavailable (B2,B3,B4 | B5,B6,B7 | all but B8A | all guidance)
for DB in "0,1,2" "3,4,5" "0,1,2,3,4,5" "0,1,2,3,4,5,6"; do
  T=$(echo $DB | tr ',' '-')
  $Q ${EV}_drop_$T $P --gpu-mem 12000 --after $AFTER -- python3 scripts/eval_dump.py $COMMON --split test --reps 1 --drop_bands $DB --tag test_drop_$T
done
