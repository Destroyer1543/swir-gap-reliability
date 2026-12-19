#!/bin/bash
# Final chain after dev decisions. usage: stage_final.sh RANK [ITERS]
# Heads: main (plong_s0) + ensemble variants; replications on plong_s1/plong_s2 (seeds), point_small
# (second predictor) and pl7_s0 (Landsat-7). Evaluation dumps/analyses chained with --after.
set -e
cd /root/sate
R=$1; IT=${2:-4000}
Q="python3 tools/gpuq.py submit"
MAINV="const,geom,feat,dis,evid,evid_nofeat,cond,audit,cond_audit,feat_rm,evid_rm,evid@g$R"
ENSV="feat_ens,evid_ens,evid_rm_ens"
REPV="const,geom,feat,evid,feat_rm,evid_rm"
# ---- heads
$Q fh_main --prio 6 --gpu-mem 16000 --after plong_s0 -- python3 scripts/train_scale.py --name fh_main --point plong_s0 --rank $R --iters $IT --workers 6 --variants $MAINV
$Q fh_ens --prio 5 --gpu-mem 16000 --after plong_s0,plong_s1,plong_s2 -- python3 scripts/train_scale.py --name fh_ens --point plong_s0 --ens plong_s1,plong_s2 --rank $R --iters $IT --workers 6 --variants $ENSV
$Q fh_s1 --prio 3 --gpu-mem 16000 --after plong_s0,plong_s1,plong_s2 -- python3 scripts/train_scale.py --name fh_s1 --point plong_s1 --ens plong_s0,plong_s2 --rank $R --iters $IT --workers 6 --variants $REPV,feat_ens,evid_rm_ens
$Q fh_s2 --prio 3 --gpu-mem 16000 --after plong_s0,plong_s1,plong_s2 -- python3 scripts/train_scale.py --name fh_s2 --point plong_s2 --ens plong_s0,plong_s1 --rank $R --iters $IT --workers 6 --variants $REPV,feat_ens,evid_rm_ens
$Q fh_small --prio 3 --gpu-mem 12000 -- python3 scripts/train_scale.py --name fh_small --point point_small --rank $R --iters $IT --workers 6 --variants $REPV
$Q fh_l7 --prio 4 --gpu-mem 12000 --after pl7_s0 -- env EVIREST_SENSOR=l7 python3 scripts/train_scale.py --name fh_l7 --point pl7_s0 --rank $R --iters $IT --workers 6 --variants $REPV,dis
# ---- main evaluation (all heads; ensemble spread from plong_s1, plong_s2)
PRIO=5 bash scripts/stage3.sh ev_main plong_s0 "" fh_main "$MAINV" $R fh_main
PRIO=2 bash scripts/stage4.sh ev_main plong_s0 "" fh_main "const,geom,feat,evid,feat_rm,evid_rm" $R fh_main
# ---- ensemble comparisons (needs all three seeds): same masks, adds ens spread + ensemble-input heads
EV2V="feat,evid,evid_rm,$ENSV"
for SPLIT in cal test geo; do
  $Q ev_ens_dump_$SPLIT --prio 4 --gpu-mem 16000 --after fh_main,fh_ens -- python3 scripts/eval_dump.py --out ev_ens --point plong_s0 --ens plong_s1,plong_s2 --heads fh_main,fh_ens --variants $EV2V --rank $R --split $SPLIT --reps 2
done
for T in test geo; do
  $Q ev_ens_an_$T --prio 4 --cpu --after ev_ens_dump_cal,ev_ens_dump_$T -- python3 scripts/analyze.py --run ev_ens --test ${T}_primary --cal cal_primary --main evid_rm --ref feat
done
# ---- replications: seeds, second predictor (cal + test + geo, primary masks)
for S in s1 s2; do
  P=plong_$S; E=$( [ $S = s1 ] && echo plong_s0,plong_s2 || echo plong_s0,plong_s1 )
  for SPLIT in cal test geo; do
    $Q ev_${S}_dump_$SPLIT --gpu-mem 14000 --after fh_$S -- python3 scripts/eval_dump.py --out ev_$S --point $P --ens $E --heads fh_$S --variants $REPV,feat_ens,evid_rm_ens --rank $R --split $SPLIT --reps 2
  done
  for T in test geo; do
    $Q ev_${S}_an_$T --cpu --after ev_${S}_dump_cal,ev_${S}_dump_$T -- python3 scripts/analyze.py --run ev_$S --test ${T}_primary --cal cal_primary --main evid_rm --ref feat
  done
done
for SPLIT in cal test geo; do
  $Q ev_small_dump_$SPLIT --gpu-mem 12000 --after fh_small -- python3 scripts/eval_dump.py --out ev_small --point point_small --heads fh_small --variants $REPV --rank $R --split $SPLIT --reps 2
done
for T in test geo; do
  $Q ev_small_an_$T --cpu --after ev_small_dump_cal,ev_small_dump_$T -- python3 scripts/analyze.py --run ev_small --test ${T}_primary --cal cal_primary --main evid_rm --ref feat
done
# ---- Landsat-7
PRIO=3 bash scripts/stage3_l7.sh ev_l7 pl7_s0 fh_l7 "$REPV,dis" $R fh_l7
# ---- preregistered H1-shift difference-in-differences (main vs learned-feature head)
$Q ev_main_did_geo --cpu --after ev_main_dump_test,ev_main_dump_geo -- python3 scripts/did.py --run ev_main --a test_primary --b geo_primary --main evid_rm --ref feat
$Q ev_main_did_stress --cpu --after ev_main_dump_test,ev_main_dump_test_stress -- python3 scripts/did.py --run ev_main --a test_primary --b test_stress --main evid_rm --ref feat
$Q ev_main_did_geo_evid --cpu --after ev_main_dump_test,ev_main_dump_geo -- python3 scripts/did.py --run ev_main --a test_primary --b geo_primary --main evid --ref feat
$Q ev_main_sweep --cpu --after ev_main_shuf_w2,ev_main_shuf_w8,ev_main_sw_stripes_w1,ev_main_sw_stripes_w2,ev_main_sw_stripes_w4,ev_main_sw_stripes_w8,ev_main_sw_stripes_w16,ev_main_sw_stripes_w32,ev_main_sw_stripes_w64,ev_main_sw_bursts_w1,ev_main_sw_bursts_w2,ev_main_sw_bursts_w4,ev_main_sw_bursts_w8,ev_main_sw_bursts_w16,ev_main_sw_bursts_w32,ev_main_sw_isolated,ev_main_sw_block2d,ev_main_sw_wholeband,ev_main_drop_0-1-2,ev_main_drop_3-4-5,ev_main_drop_0-1-2-3-4-5,ev_main_drop_0-1-2-3-4-5-6,ev_main_dump_cal -- python3 scripts/sweep_table.py --run ev_main --heads feat,evid,evid_rm,feat_ens
$Q ev_main_ambig --gpu-mem 8000 --after ev_main_dump_test -- python3 scripts/ambiguity.py --run ev_main --test test_primary
$Q ev_main_downstream --cpu --after ev_main_dump_cal,ev_main_dump_test -- python3 scripts/downstream.py --run ev_main --test test_primary --cal cal_primary --scores feat,evid,evid_rm
