#!/bin/bash
# Review R3: competitor heads (fh_comp) evaluated with the original heads (fh_main) on identical masks.
# feat/evid_rm come from fh_main (first match wins); rm, geom_tex, feat_wide, evid_rm_nofeat from fh_comp.
# ev_comprep: fh_comp's retrained feat/evid_rm (head-training reproducibility), test PRIMARY only.
set -e
cd /root/sate
Q="python3 tools/gpuq.py submit"; P="--prio ${PRIO:-5}"
V=const,geom,feat,feat_rm,evid,evid_rm,rm,geom_tex,feat_wide,evid_rm_nofeat
C="--out ev_comp --point plong_s0 --heads fh_main,fh_comp --variants $V --rank 5"
$Q ev_comp_dump_cal $P --gpu-mem 14000 --after fh_comp -- python3 scripts/eval_dump.py $C --split cal --reps 2
$Q ev_comp_dump_test $P --gpu-mem 14000 --after fh_comp -- python3 scripts/eval_dump.py $C --split test --reps 2
$Q ev_comp_dump_geo $P --gpu-mem 14000 --after fh_comp -- python3 scripts/eval_dump.py $C --split geo --reps 2
$Q ev_comp_dump_test_stress $P --gpu-mem 14000 --after fh_comp -- python3 scripts/eval_dump.py $C --split test --reps 1 --spec stress --tag test_stress
$Q ev_comp_dump_test_block2d $P --gpu-mem 14000 --after fh_comp -- python3 scripts/eval_dump.py $C --split test --reps 1 --spec stress --family block2d --tag test_block2d
for T in test_primary geo_primary test_stress test_block2d; do
  D=ev_comp_dump_$(echo $T | sed 's/_primary$//')
  $Q ev_comp_an_$T $P --cpu --after ev_comp_dump_cal,$D -- python3 scripts/analyze.py --run ev_comp --test $T --cal cal_primary --main evid_rm
  $Q ev_comp_cov_$T $P --cpu --after ev_comp_dump_cal,$D -- python3 scripts/covdraws.py ev_comp cal_primary $T feat,feat_wide,rm,geom_tex,evid_rm_nofeat,evid_rm 50
done
R="--out ev_comprep --point plong_s0 --heads fh_comp --variants feat,evid_rm --rank 5"
$Q ev_comprep_dump_test $P --gpu-mem 14000 --after fh_comp -- python3 scripts/eval_dump.py $R --split test --reps 2
$Q ev_comprep_dump_cal $P --gpu-mem 14000 --after fh_comp -- python3 scripts/eval_dump.py $R --split cal --reps 2
$Q ev_comprep_an_test $P --cpu --after ev_comprep_dump_cal,ev_comprep_dump_test -- python3 scripts/analyze.py --run ev_comprep --test test_primary --cal cal_primary --main evid_rm
