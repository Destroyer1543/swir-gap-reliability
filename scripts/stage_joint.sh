#!/bin/bash
# Joint mean-variance comparator (RESEARCH.md §1.4i): smoke run, training, dumps on the ev3 masks, comparison.
set -e
cd /root/sate
Q="python3 tools/gpuq.py submit"
$Q joint_smoke --prio 9 --gpu-mem 12000 -- python3 scripts/train_joint.py --name joint_smoke --init plong_s0 --iters 30 --eval_every 30 --workers 8
$Q joint_s0 --prio 9 --gpu-mem 12000 --after joint_smoke -- python3 scripts/train_joint.py --name joint_s0 --init plong_s0 --iters 20000 --eval_every 2000 --workers 8
EJ="python3 scripts/eval_joint.py --name joint_s0"
$Q joint_dump_cal --prio 9 --gpu-mem 12000 --after joint_s0 -- $EJ --split cal --spec primary --reps 2 --tag cal_primary
$Q joint_dump_test --prio 9 --gpu-mem 12000 --after joint_s0 -- $EJ --split test --spec primary --reps 2 --tag test_primary
$Q joint_dump_test_stress --prio 9 --gpu-mem 12000 --after joint_s0 -- $EJ --split test --spec stress --reps 1 --tag test_stress
$Q joint_dump_test_block2d --prio 9 --gpu-mem 12000 --after joint_s0 -- $EJ --split test --spec stress --reps 1 --family block2d --tag test_block2d
$Q joint_compare --prio 9 --cpu --after joint_dump_cal,joint_dump_test,joint_dump_test_stress,joint_dump_test_block2d -- \
  python3 scripts/joint_compare.py cal_primary test_primary test_stress test_block2d
echo "joint comparator submitted"
