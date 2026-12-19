#!/bin/bash
# Post-hoc (logged RESEARCH.md §1.4e, 2026-10-22): reproducibility of out-of-distribution head behaviour under
# guidance-band removal across head-training seeds (ev3_rep1/2: same U-Net) and predictor+head seeds (ev3_s1/2).
# Motivation: v2 -> v3 retraining changed drop_0-1-2 pixel-90 coverage of every head (evid_rm 0.755 -> 0.150).
cd /root/sate
Q="python3 tools/gpuq.py submit"
ED="python3 scripts/eval_dump.py"
gpu() { local n=$1 p=$2 m=$3 a=$4; shift 4; $Q $n --prio $p --gpu-mem $m ${a:+--after $a} -- "$@"; }
cpu() { local n=$1 p=$2 a=$3; shift 3; $Q $n --prio $p --cpu ${a:+--after $a} -- "$@"; }
for R in rep1 rep2 s1 s2; do
  case $R in
    rep*) C="--out ev3_$R --point plong_s0 --heads fh3_$R --variants feat,evid_rm --rank 5"; H=feat,evid_rm ;;
    s1) C="--out ev3_s1 --point plong_s1 --ens plong_s0,plong_s2 --heads fh3_s1 --variants feat,evid,evid_rm --rank 5"; H=feat,evid,evid_rm ;;
    s2) C="--out ev3_s2 --point plong_s2 --ens plong_s0,plong_s1 --heads fh3_s2 --variants feat,evid,evid_rm --rank 5"; H=feat,evid,evid_rm ;;
  esac
  J=""
  for DB in "0,1,2" "3,4,5"; do
    T=$(echo $DB | tr ',' '-')
    gpu ev3_${R}_drop_$T 6 12000 "" $ED $C --split test --reps 1 --drop_bands $DB --tag test_drop_$T
    J=$J,ev3_${R}_drop_$T
  done
  cpu ev3_${R}_sweepdrop 6 ${J#,} python3 scripts/sweep_table.py --run ev3_$R --heads $H --tags test_drop_0-1-2,test_drop_3-4-5 --out sweep_drop
done
