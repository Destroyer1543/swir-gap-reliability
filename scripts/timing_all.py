"""Inference cost of every compared method under one protocol (RESEARCH.md §1.4j J5): timing.py plus the joint mean-variance
network and the boosted model's prediction step, measured in the same run on the same batches.


Times each stage of the frozen pipeline on test chips (256x256 context, central 128x128 scored) with CUDA events:
U-Net point pass, geometry completion, local spectral evidence, re-mask audit (3 extra U-Net passes), scale head.
Method cost = sum of its stages: feat = unet+geom+head; feat_rm = +remask; evid = +local; evid_rm = +local+remask.
Reported as ms per chip and s per output megapixel (128x128 scored pixels per chip), median over timed batches,
plus peak GPU memory per stage. The GPU is shared, so medians over repeated batches are reported.
Boosted model: predict() on as many stored feature rows as the batch has scored hidden entries (CPU).
usage: timing_all.py --heads fh3_main,fh3_rm --tag r1 [--joint joint_s0]
"""
import argparse, json, os, sys, time
import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader

from evirest.data.dataset import ChipStore, MaskedChips, get_stats, fetch_x
from evirest.data import gaps
from evirest.models.reconstructor import build_masks
from evirest.models.scale import ScaleHead, assemble
from evirest.pipeline import load_point, tta_spread
from evirest.evidence.local import local_evidence
from evirest.evidence.remask import remask_audit
from evirest.evidence.geometry import geometry_from_compact
from evirest.config import SWIR
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json (review round 3)

ROOT = "/root/sate"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from train_joint import load_joint  # noqa: E402
from raw_gbm import features  # noqa: E402
from evirest.evaluation.metrics import load_dump  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tag", default="", help="output timing_<tag>.json (repeated runs on the shared GPU)")
    ap.add_argument("--nbatch", type=int, default=30)
    ap.add_argument("--point", default="plong_s0")
    ap.add_argument("--heads", default="fh_main")
    ap.add_argument("--rank", type=int, default=5)
    ap.add_argument("--joint", default="joint_s0")
    ap.add_argument("--gbm", default="ev3_raw/gbm_dev_primary.joblib")
    ap.add_argument("--gbm_rows", default="ev3_raw/dump_test_primary.npz")
    a = ap.parse_args()
    dev = torch.device("cuda")
    mean_np, std_np = get_stats()
    mean, std = torch.tensor(mean_np, device=dev), torch.tensor(std_np, device=dev)
    model = load_point(a.point, dev)
    joint = load_joint(a.joint, dev)
    gbm = joblib.load(f"{ROOT}/runs/{a.gbm}")
    Xg = features(load_dump(f"{ROOT}/runs/{a.gbm_rows}"))
    heads = {}
    for v in ("feat", "feat_rm", "evid", "evid_rm"):
        src = [r for r in a.heads.split(",") if os.path.exists(f"{ROOT}/runs/{r}/head_{v}.pt")][0]  # first match
        ck = torch.load(f"{ROOT}/runs/{src}/head_{v}.pt", map_location="cpu", weights_only=False)
        h = ScaleHead(ck["cin"], 0.005 * std_np[SWIR], **ck.get("arch", {}))
        h.load_state_dict(ck["state"])
        heads[v] = h.to(dev).eval()
    st = ChipStore(["test"])
    ds = MaskedChips(st, gaps.PRIMARY, seed_base=40_000_000, with_geom=True,
                     index=np.arange(a.batch * (a.nbatch + 5)))
    dl = DataLoader(ds, batch_size=a.batch, num_workers=4)
    stages = ["unet", "geom", "local", "remask", "tta", "head_feat", "head_feat_rm", "head_evid", "head_evid_rm", "joint", "gbm_predict"]
    times = {s: [] for s in stages}
    mem = {s: 0 for s in stages}
    cpu_geom = []

    def timed(name, fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        r = fn()
        e1.record()
        torch.cuda.synchronize()
        times[name].append(e0.elapsed_time(e1))
        mem[name] = max(mem[name], torch.cuda.max_memory_allocated() - base)
        return r

    t_cpu = time.time()
    with torch.no_grad():
        for bi, b in enumerate(dl):
            cpu_geom.append((time.time() - t_cpu) / a.batch)  # loader time incl. compact geometry (CPU workers)
            x, v, d = fetch_x(b, st, dev), b["v"].to(dev), b["d"].to(dev)
            M, T = build_masks(v, d)

            def unet():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return model(x, M, return_feat=True)
            xhat, prop, feat = timed("unet", unet)
            h = feat[:, :, 64:192, 64:192].float()
            geom = timed("geom", lambda: geometry_from_compact(b["geomc"].to(dev).int(), M[:, SWIR], M[:, :M.shape[1] - 2].all(1)))
            ev = timed("local", lambda: local_evidence(x, M, mean, std, prop=prop.float(), rank=a.rank))
            rm = timed("remask", lambda: remask_audit(model, x, M, T, SWIR))
            timed("tta", lambda: tta_spread(model, x, M))  # 8 passes incl. identity (the unet pass is reused in practice)
            for vname in ("feat", "feat_rm", "evid", "evid_rm"):
                z = assemble(vname, h, geom, ev["feats"], None, rm)
                timed(f"head_{vname}", lambda: heads[vname](z))

            def jpass():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return joint(x, M)
            timed("joint", jpass)
            nh = int(T[:, :, 64:192, 64:192].sum())
            t1 = time.perf_counter()
            gbm.predict(Xg[:nh])
            times["gbm_predict"].append(1e3 * (time.perf_counter() - t1))
            if bi == 0:  # warm-up batch discarded
                for s in stages:
                    times[s].clear()
            if bi >= a.nbatch:
                break
            t_cpu = time.time()
    med = {s: float(np.median(times[s])) / a.batch for s in stages}  # ms per chip
    import subprocess
    util = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip().splitlines()
    methods = dict(feat=["unet", "geom", "head_feat"], feat_rm=["unet", "geom", "remask", "head_feat_rm"],
                   evid=["unet", "geom", "local", "head_evid"], evid_rm=["unet", "geom", "local", "remask", "head_evid_rm"],
                   feat_tta=["geom", "tta", "head_feat"],  # tta includes the identity pass; head cost ≈ feat head
                   joint=["joint"], raw_dis=["unet", "local"], raw_rm=["unet", "remask"], raw_gbm=["unet", "geom", "local", "remask", "gbm_predict"])
    mpx = 128 * 128 / 1e6
    res = dict(gpu=torch.cuda.get_device_name(0), batch=a.batch, n_timed_batches=len(times["unet"]),
               ms_per_chip=med, peak_mem_mb={s: mem[s] / 2 ** 20 for s in stages},
               method_ms_per_chip={m: sum(med[s] for s in ss) for m, ss in methods.items()},
               method_s_per_output_mpx={m: sum(med[s] for s in ss) / 1e3 / mpx for m, ss in methods.items()},
               overhead_vs_feat={m: sum(med[s] for s in ss) / sum(med[s] for s in methods["feat"]) for m, ss in methods.items()},
               cpu_loader_s_per_chip_median=float(np.median(cpu_geom[1:])),
               note="GPU shared with other users; medians over batches. Loader time includes CPU mask/geometry prep.",
               time=time.strftime("%Y-%m-%d %H:%M:%S"), gpu_util_at_end=util,
               visible_device=os.environ.get("CUDA_VISIBLE_DEVICES", "all"), heads=a.heads)
    print(json.dumps(res, indent=1))
    fn = f"timing_all_{a.tag}.json"
    json.dump(res, open(f"{ROOT}/runs/{os.environ.get('EVIREST_MAIN_RUN', 'ev_main')}/{fn}", "w"), indent=1)


if __name__ == "__main__":
    main()
