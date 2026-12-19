#!/bin/bash
# F2 fairness control: heads (and optionally the U-Net) trained on BROAD masks; calibrated on cal BROAD;
# evaluated on BROAD/PRIMARY test, geo BROAD, and never-trained gap families (2-D blocks, whole-band loss).
# usage: stage_broad.sh EV POINT HEADS AFTER
set -e
cd /root/sate
EV=$1; POINT=$2; HEADS=$3; AFTER=$4
Q="python3 tools/gpuq.py submit"
V="const,geom,feat,dis,feat_rm,evid,evid_rm"
C="--out $EV --point $POINT --heads $HEADS --variants $V --rank 5 --workers 4"
$Q ${EV}_heads --prio 6 --gpu-mem 16000 --after $AFTER -- python3 scripts/train_scale.py --name $HEADS --point $POINT --spec broad --rank 5 --iters 4000 --workers 6 --variants $V
$Q ${EV}_dump_cal_broad --prio 6 --gpu-mem 14000 --after ${EV}_heads -- python3 scripts/eval_dump.py $C --split cal --spec broad --reps 2 --tag cal_broad
$Q ${EV}_dump_test_broad --prio 6 --gpu-mem 14000 --after ${EV}_heads -- python3 scripts/eval_dump.py $C --split test --spec broad --reps 2 --tag test_broad
$Q ${EV}_dump_test_block2d --prio 6 --gpu-mem 14000 --after ${EV}_heads -- python3 scripts/eval_dump.py $C --split test --spec stress --family block2d --reps 1 --tag test_block2d
$Q ${EV}_dump_test_primary --prio 5 --gpu-mem 14000 --after ${EV}_heads -- python3 scripts/eval_dump.py $C --split test --spec primary --reps 2 --tag test_primary
$Q ${EV}_dump_geo_broad --prio 5 --gpu-mem 14000 --after ${EV}_heads -- python3 scripts/eval_dump.py $C --split geo --spec broad --reps 1 --tag geo_broad
for T in test_broad test_block2d test_primary geo_broad; do
  $Q ${EV}_an_$T --prio 5 --cpu --after ${EV}_dump_cal_broad,${EV}_dump_$T -- python3 scripts/analyze.py --run $EV --test $T --cal cal_broad --main evid_rm --ref feat --abstain
done
$Q ${EV}_did_block2d --prio 5 --cpu --after ${EV}_dump_test_broad,${EV}_dump_test_block2d -- python3 scripts/did.py --run $EV --a test_broad --b test_block2d --main evid_rm --ref feat
