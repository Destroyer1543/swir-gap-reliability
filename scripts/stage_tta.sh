#!/bin/bash
# Review R3 (equal inference budget): TTA-spread heads vs evid_rm on identical masks.
set -e
cd /root/sate
Q="python3 tools/gpuq.py submit"; P="--prio ${PRIO:-4}"
$Q fh_tta $P --gpu-mem 20000 -- python3 scripts/train_scale.py --name fh_tta --point plong_s0 --rank 5 --iters 4000 --workers 6 --variants feat,tta,feat_tta
C="--out ev_tta --point plong_s0 --heads fh_main,fh_tta --variants geom,feat,evid_rm,tta,feat_tta --rank 5"
$Q ev_tta_dump_cal $P --gpu-mem 14000 --after fh_tta -- python3 scripts/eval_dump.py $C --split cal --reps 2
$Q ev_tta_dump_test $P --gpu-mem 14000 --after fh_tta -- python3 scripts/eval_dump.py $C --split test --reps 2
$Q ev_tta_dump_geo $P --gpu-mem 14000 --after fh_tta -- python3 scripts/eval_dump.py $C --split geo --reps 2
$Q ev_tta_dump_test_stress $P --gpu-mem 14000 --after fh_tta -- python3 scripts/eval_dump.py $C --split test --reps 1 --spec stress --tag test_stress
$Q ev_tta_dump_test_block2d $P --gpu-mem 14000 --after fh_tta -- python3 scripts/eval_dump.py $C --split test --reps 1 --spec stress --family block2d --tag test_block2d
for T in test_primary geo_primary test_stress test_block2d; do
  D=ev_tta_dump_$(echo $T | sed 's/_primary$//')
  $Q ev_tta_an_$T $P --cpu --after ev_tta_dump_cal,$D -- python3 scripts/analyze.py --run ev_tta --test $T --cal cal_primary --main evid_rm
  $Q cd_ev_tta_$T $P --cpu --after ev_tta_dump_cal,$D -- python3 scripts/conformal_detail.py ev_tta cal_primary $T --heads geom,feat,tta,feat_tta,evid_rm
  $Q es_ev_tta_$T $P --cpu --after $D -- python3 scripts/effect_size.py ev_tta $T --comp feat_tta --nboot 1000
done
