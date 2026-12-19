#!/bin/bash
# Final-review analyses (RESEARCH.md §1.4j, J1-J8). No compute module changes (6e543dab1215); new scripts only.
# usage: bash scripts/stage_v3_final.sh
set -e
cd /root/sate
Q="python3 tools/gpuq.py submit"
gpu() { local n=$1 p=$2 m=$3 a=$4; shift 4; $Q $n --prio $p --gpu-mem $m ${a:+--after $a} -- "$@"; }
cpu() { local n=$1 p=$2 a=$3; shift 3; $Q $n --prio $p --cpu ${a:+--after $a} -- "$@"; }
ED="python3 scripts/eval_dump.py"
CD="python3 scripts/conformal_detail.py"
EJ="python3 scripts/eval_joint.py"
JW="python3 scripts/eval_joint_width.py"
JC="python3 scripts/joint_compare2.py"
V=feat,feat_tta,evid,feat_rm,evid_rm
AQ="env EVIREST_SENSOR=modis_aqua"

# ---------------- J1 factorial: cells that already exist are linked, not recomputed
mkdir -p runs/ev3_tc_p runs/ev3_tc_b
lnk() { ln -sf ../$1/dump_$2.npz runs/$3/dump_$2.npz; ln -sf ../$1/dump_$2.npz.sha256 runs/$3/dump_$2.npz.sha256
        ln -sf ../$1/provenance_$2.json runs/$3/provenance_$2.json; }
for T in cal_primary test_primary test_stress test_block2d test_stripes_w64; do lnk ev3 $T ev3_tc_p; done
for T in cal_broad test_primary test_block2d; do lnk ev3_broad $T ev3_tc_b; done
PC="--out ev3_tc_p --point plong_s0 --heads fh3_main,fh3_rm,fh3_tta --variants $V --rank 5"
BC="--out ev3_tc_b --point plong_s0 --heads fh3_broad --variants $V --rank 5"
gpu tc_p_dump_cal_broad 9 14000 "" $ED $PC --split cal --spec broad --reps 2 --tag cal_broad
gpu tc_b_dump_cal_primary 9 14000 "" $ED $BC --split cal --reps 2 --tag cal_primary
gpu tc_b_dump_test_stress 9 14000 "" $ED $BC --split test --reps 1 --spec stress --tag test_stress
gpu tc_b_dump_w64 9 14000 "" $ED $BC --split test --reps 1 --spec stress --family stripes --width 64 --tag test_stripes_w64
gpu joint_dump_cal_broad 9 12000 "" $EJ --name joint_s0 --split cal --spec broad --reps 2 --tag cal_broad
for T in test_primary test_stress test_block2d test_stripes_w64; do
  cpu tc_pp_$T 8 "" $CD ev3_tc_p cal_primary $T --heads $V --cal_unit cluster
  cpu tc_pb_$T 8 tc_p_dump_cal_broad $CD ev3_tc_p cal_broad $T --heads $V --cal_unit cluster
  A=tc_b_dump_cal_primary; B=""
  [ $T = test_stress ] && A=$A,tc_b_dump_test_stress && B=tc_b_dump_test_stress
  [ $T = test_stripes_w64 ] && A=$A,tc_b_dump_w64 && B=tc_b_dump_w64
  cpu tc_bp_$T 8 $A $CD ev3_tc_b cal_primary $T --heads $V --cal_unit cluster
  cpu tc_bb_$T 8 "$B" $CD ev3_tc_b cal_broad $T --heads $V --cal_unit cluster
done

# ---------------- J3 reference coverage across widths, joint model on the same stripes
JWA=""
for W in 1 2 4 8 16 32 64; do
  S=primary; [ $W -gt 8 ] && S=stress
  gpu joint_w$W 8 12000 "" $JW --name joint_s0 --spec $S --family stripes --width $W --tag test_stripes_w$W
  JWA=$JWA,joint_w$W
  H=feat,evid,feat_rm,evid_rm; [ $W -ge 32 ] && H=$V
  cpu ev3_cdcl_w$W 7 "" $CD ev3 cal_primary test_stripes_w$W --heads $H --cal_unit cluster
done
cpu joint_cmp_widths 7 ${JWA#,} $JC --joint ev3_joint --ev ev3 --cal cal_primary test_stripes_w1 test_stripes_w2 test_stripes_w4 \
  test_stripes_w8 test_stripes_w16 test_stripes_w32 test_stripes_w64
cpu joint_cmp_calbroad 8 tc_p_dump_cal_broad,joint_dump_cal_broad,joint_w64 $JC --joint ev3_joint --ev ev3_tc_p --cal cal_broad \
  test_primary test_stress test_block2d test_stripes_w64

# ---------------- J2 cluster-equal interval score (boosted model refitted exactly and saved)
cpu gbm_save_s2 9 "" python3 scripts/gbm_fit_save.py ev3_raw dev_primary
cpu refis_s2 8 gbm_save_s2 python3 scripts/reference_is.py ev3_raw cal_primary test_primary test_stress test_block2d \
  --spec dev_primary --gbm dev_primary --joint ev3_joint
for M in aq mod_b6 mod; do
  cpu gbm_save_$M 9 "" $AQ python3 scripts/gbm_fit_save.py ev3_${M}_raw dev_aquapseudo
  cpu refis_$M 8 gbm_save_$M $AQ python3 scripts/reference_is.py ev3_${M}_raw cal_aquapseudo test_aquapseudo --spec dev_aquapseudo --gbm dev_aquapseudo
done

# ---------------- J4 mechanism, J5 timing, J6 Terra exactness
cpu mechanism 7 joint_w64 python3 scripts/coverage_mechanism.py
PREV=gbm_save_s2
for k in 1 2 3; do
  gpu timing_all_r$k 4 10000 $PREV env EVIREST_MAIN_RUN=ev3 python3 scripts/timing_all.py --heads fh3_main,fh3_rm --tag r$k
  PREV=timing_all_r$k
done
cpu terra_exact 7 "" env EVIREST_SENSOR=modis_aquax python3 scripts/terra_exact.py ev3_aq test

# ---------------- J8 published Aqua comparator
WC="python3 scripts/run_wclf.py"
cpu wclf_aq 9 "" $AQ $WC ev3_aq test_aquapseudo --spec primary --reps 2 --real_mask pseudo --workers 16
cpu wclf_s2_test 7 "" $WC ev3 test_primary --every 6 --reps 2 --workers 16
cpu wclf_s2_stress 7 "" $WC ev3 test_stress --every 6 --reps 1 --spec stress --workers 16
cpu wclf_s2_block 7 "" $WC ev3 test_block2d --every 6 --reps 1 --spec stress --family block2d --workers 16

# ---------------- J7 joint comparator scope: second seed, BROAD regime
TR="python3 scripts/train_joint.py --iters 20000 --eval_every 2000 --workers 8"
gpu joint_s1 6 12000 "" $TR --name joint_s1 --init plong_s1 --seed 1
gpu joint_broad 6 12000 "" $TR --name joint_broad --init plong_broad --spec broad
for N in s1 broad; do
  O=ev3_joint_$N; X="$EJ --name joint_$N --out $O"
  if [ $N = s1 ]; then gpu j${N}_cal 6 12000 joint_$N $X --split cal --spec primary --reps 2 --tag cal_primary
  else gpu j${N}_cal 6 12000 joint_$N $X --split cal --spec broad --reps 2 --tag cal_broad
       gpu j${N}_tbroad 6 12000 joint_$N $X --split test --spec broad --reps 2 --tag test_broad; fi
  gpu j${N}_tp 6 12000 joint_$N $X --split test --spec primary --reps 2 --tag test_primary
  gpu j${N}_ts 6 12000 joint_$N $X --split test --spec stress --reps 1 --tag test_stress
  gpu j${N}_tb 6 12000 joint_$N $X --split test --spec stress --reps 1 --family block2d --tag test_block2d
done
cpu js1_cmp 6 js1_cal,js1_tp,js1_ts,js1_tb $JC --joint ev3_joint_s1 --ev ev3 --cal cal_primary test_primary test_stress test_block2d
cpu jbroad_cmp 6 jbroad_cal,jbroad_tp,jbroad_ts,jbroad_tb,tc_b_dump_test_stress $JC --joint ev3_joint_broad --ev ev3_tc_b --cal cal_broad \
  test_primary test_stress test_block2d
cpu jbroad_cmp2 6 jbroad_cal,jbroad_tp,jbroad_tb,jbroad_tbroad $JC --joint ev3_joint_broad --ev ev3_broad2 --cal cal_broad \
  test_primary test_block2d test_broad
echo "final-review analyses submitted"
