#!/bin/bash
# v3 canonical rerun (review round 2): every reliability head retrained under ONE code version (fixed local.py,
# reproducible batches). All S2 arms share seed 0 -> identical batches across the split runs.
# Genuine-Aqua defect-aware predictor pmod_aq: pmod_b6 fine-tuned (20k it) on the Aqua product (dead b6 never input/target),
# targets = PRIMARY gaps or pseudo-dead (donor dead-detector pattern on working detectors), p = 0.5.
set -e
cd /root/sate
Q="python3 tools/gpuq.py submit"
TS="python3 scripts/train_scale.py --rank 5 --iters 4000 --workers 6"
MV=const,geom,feat,evid,feat_rm,evid_rm,dis,rm,evid_rm_nofeat,tta,feat_tta   # MODIS arms
# ---- MODIS (acceptance-critical): genuine-Aqua predictor first (longest chain)
$Q pmod_aq --prio 9 --gpu-mem 14000 -- env EVIREST_GPU_STORE=1 EVIREST_SENSOR=modis_aqua python3 scripts/train_point.py --name pmod_aq --seed 0 --iters 20000 --lr 1e-4 --eval_every 2500 --workers 8 --real_mask mix_pseudo --init pmod_b6
$Q fh3_aq --prio 9 --gpu-mem 18000 --after pmod_aq -- env EVIREST_GPU_STORE=1 EVIREST_SENSOR=modis_aqua $TS --name fh3_aq --point pmod_aq --variants $MV --real_mask mix_pseudo
$Q fh3_mod_b6 --prio 8 --gpu-mem 18000 -- env EVIREST_GPU_STORE=1 EVIREST_SENSOR=modis $TS --name fh3_mod_b6 --point pmod_b6 --variants $MV --real_mask mix_swir1
$Q fh3_mod --prio 7 --gpu-mem 18000 -- env EVIREST_GPU_STORE=1 EVIREST_SENSOR=modis $TS --name fh3_mod --point pmod_s0 --variants $MV
# ---- Sentinel-2 main predictor plong_s0: all arms, identical batches (seed 0)
$Q fh3_rm --prio 8 --gpu-mem 18000 -- $TS --name fh3_rm --point plong_s0 --variants feat_rm,evid_rm,rm,evid_rm_nofeat,geom_tex,feat_wide
$Q fh3_main --prio 8 --gpu-mem 16000 -- $TS --name fh3_main --point plong_s0 --variants const,geom,feat,dis,evid,evid_nofeat,cond,audit,cond_audit,evid@g5
$Q fh3_tta --prio 8 --gpu-mem 20000 -- $TS --name fh3_tta --point plong_s0 --variants tta,feat_tta
$Q fh3_ens --prio 6 --gpu-mem 16000 -- $TS --name fh3_ens --point plong_s0 --ens plong_s1,plong_s2 --variants feat_ens,evid_ens,evid_rm_ens
# head-training reproducibility: other seeds (different batches and initializations)
$Q fh3_rep1 --prio 6 --gpu-mem 16000 -- $TS --name fh3_rep1 --point plong_s0 --variants feat,evid_rm --seed 1
$Q fh3_rep2 --prio 5 --gpu-mem 16000 -- $TS --name fh3_rep2 --point plong_s0 --variants feat,evid_rm --seed 2
# ---- fairness control F2 (BROAD), incl. the equal-budget comparator
$Q fh3_broad --prio 5 --gpu-mem 20000 -- $TS --name fh3_broad --point plong_s0 --spec broad --variants const,geom,feat,dis,feat_rm,evid,evid_rm,feat_tta
$Q fh3_broad2 --prio 5 --gpu-mem 20000 -- $TS --name fh3_broad2 --point plong_broad --spec broad --variants const,geom,feat,dis,feat_rm,evid,evid_rm,feat_tta
# ---- replications: seeds, second predictor, Landsat-7
REPV=const,geom,feat,evid,feat_rm,evid_rm
$Q fh3_s1 --prio 4 --gpu-mem 16000 -- $TS --name fh3_s1 --point plong_s1 --ens plong_s0,plong_s2 --variants $REPV,feat_ens,evid_rm_ens
$Q fh3_s2 --prio 4 --gpu-mem 16000 -- $TS --name fh3_s2 --point plong_s2 --ens plong_s0,plong_s1 --variants $REPV,feat_ens,evid_rm_ens
$Q fh3_small --prio 4 --gpu-mem 12000 -- $TS --name fh3_small --point point_small --variants $REPV
$Q fh3_l7 --prio 4 --gpu-mem 12000 -- env EVIREST_SENSOR=l7 $TS --name fh3_l7 --point pl7_s0 --variants $REPV,dis
