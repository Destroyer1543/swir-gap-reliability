"""Fit matched scale heads (all variants jointly on identical batches) on the uncfit split.

Point predictor(s) are frozen. Checkpoint per head selected by dev Gaussian NLL.
Batch order, masks and augmentations depend only on --seed and --workers (explicit loader generator),
and each head's initialization only on (seed, variant name): variants trained in separate runs with
the same seed see identical batches.
"""
import argparse, json, os, time, zlib
import numpy as np
import torch
from torch.utils.data import DataLoader

from evirest.data.dataset import ChipStore, MaskedChips, get_stats
from evirest.data import gaps
from evirest.models.scale import ScaleHead, VARIANTS, assemble, n_inputs, gaussian_nll, parse_variant, head_arch, TTA_VARIANTS
from evirest.pipeline import load_point, frozen_step
from evirest.config import SWIR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def aurc_mae(err, score, lo=0.5):
    """Normalized area under MAE-retention over retention in [lo,1] (pooled, quick version)."""
    o = np.argsort(score)
    e = err[o]
    n = len(e)
    cm = np.cumsum(e, dtype=np.float64) / np.arange(1, n + 1)
    ks = np.linspace(lo, 1.0, 51)
    vals = cm[np.clip((ks * n).astype(int) - 1, 0, n - 1)]
    return float(np.trapezoid(vals, ks) / (1 - lo))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--point", required=True, help="run name of the fixed point predictor")
    ap.add_argument("--ens", default="", help="comma list of extra point runs for ensemble spread")
    ap.add_argument("--variants", default="const,geom,feat,evid,evid_nofeat,cond,audit,dis,cond_audit")
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=3)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--evid_mode", default="local")
    ap.add_argument("--spec", default="primary", help="training/dev mask mixture: primary | broad")
    ap.add_argument("--real_mix", action="store_true", help="MODIS: mix the chip's real Aqua b6 dead-detector pattern (p=0.5)")
    ap.add_argument("--real_mask", default=None, help="MaskedChips real_mask for training/dev (e.g. mix_pseudo)")
    a = ap.parse_args()
    rmask = a.real_mask or ("mix_swir1" if a.real_mix else None)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = os.path.join(ROOT, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "args.json"), "w"), indent=1)
    from evirest.provenance import record
    pts = [a.point] + [n for n in a.ens.split(",") if n]
    record(out, "train", __file__, vars(a), [os.path.join(ROOT, "runs", n, "best.pt") for n in pts])
    dev = torch.device("cuda")
    mean_np, std_np = get_stats()
    mean, std = torch.tensor(mean_np, device=dev), torch.tensor(std_np, device=dev)
    models = [load_point(a.point, dev)] + [load_point(n, dev) for n in a.ens.split(",") if n]
    variants = a.variants.split(",")
    base = {v: parse_variant(v)[0] for v in variants}
    specs = sorted({parse_variant(v)[1] for v in variants if parse_variant(v)[1] is not None})
    if any(VARIANTS[base[v]][3] for v in variants):
        assert len(models) > 1, "ensemble variants need --ens"
    n_h = models[0].net.feat_dim
    smin = 0.005 * std_np[SWIR]
    heads = {}
    for v in variants:  # initialization depends only on (seed, variant)
        torch.manual_seed(a.seed * 1_000_003 + zlib.crc32(v.encode()))
        heads[v] = ScaleHead(n_inputs(base[v], n_h), smin, **head_arch(base[v])).to(dev)
    opts = {v: torch.optim.AdamW(heads[v].parameters(), lr=a.lr, weight_decay=1e-4) for v in variants}
    scheds = {v: torch.optim.lr_scheduler.CosineAnnealingLR(opts[v], a.iters) for v in variants}
    tr = ChipStore(["uncfit"])
    dv = ChipStore(["dev"])
    print(f"uncfit chips {len(tr)} groups {tr.df.group_id.nunique()} | dev chips {len(dv)}", flush=True)
    tl = DataLoader(MaskedChips(tr, gaps.SPECS[a.spec], augment=True, with_geom=True, real_mask=rmask),
                    batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=True,
                    worker_init_fn=lambda w: np.random.seed(a.seed * 7919 + w),
                    generator=torch.Generator().manual_seed(a.seed))
    dl = DataLoader(MaskedChips(dv, gaps.SPECS[a.spec], seed_base=20_000_000, with_geom=True, real_mask=rmask),
                    batch_size=32, num_workers=a.workers)
    need_evid = any(VARIANTS[base[v]][2] and parse_variant(v)[1] is None for v in variants)
    need_rm = any(VARIANTS[base[v]][4] for v in variants)
    need_tta = any(base[v] in TTA_VARIANTS for v in variants)

    def inputs(o, v):
        sp = parse_variant(v)[1]
        ev = o["evid_sets"][sp] if sp is not None else o.get("evid")
        return assemble(base[v], o["h"], o["geom"], ev, o.get("ens_std"), o.get("remask"), o.get("tex"), o.get("tta_std"))

    # input normalization statistics over hidden pixels (first batches)
    acc = {v: [] for v in variants}
    def cycle(loader):
        while True:
            for b in loader:
                yield b
    it_tl = cycle(tl)
    fp = []
    for _ in range(15):
        b0 = next(it_tl)
        fp.append([int(t) for t in b0["seed"][:4]] + [int(t) for t in b0["idx"][:4]])
        o = frozen_step(b0, tr, models, mean, std, dev, a.rank, need_evid, evid_mode=a.evid_mode, need_remask=need_rm, evid_specs=specs, need_tta=need_tta)
        Tm = o["T"].any(1)
        for v in variants:
            z = inputs(o, v)
            if z.shape[1]:
                acc[v].append(z.permute(0, 2, 3, 1)[Tm][::7])
    for v in variants:
        if acc[v]:
            z = torch.cat(acc[v])
            heads[v].set_norm(z.mean(0), z.std(0))
    json.dump(dict(first_batches=fp), open(os.path.join(out, "batch_fingerprint.json"), "w"))

    @torch.no_grad()
    def evaluate():
        for h in heads.values():
            h.eval()
        nll = {v: 0.0 for v in variants}
        n = 0
        errs, scores = [], {v: [] for v in variants}
        for b in dl:
            o = frozen_step(b, dv, models, mean, std, dev, a.rank, need_evid, evid_mode=a.evid_mode, need_remask=need_rm, evid_specs=specs, need_tta=need_tta)
            r = o["xhat"] - o["x"]
            T = o["T"]
            errs.append(r.abs()[T].cpu().numpy())
            for v in variants:
                s = heads[v](inputs(o, v))
                nll[v] += gaussian_nll(s, r, T).item() * T.sum().item()
                scores[v].append(s[T].cpu().numpy())
            n += T.sum().item()
        for h in heads.values():
            h.train()
        e = np.concatenate(errs)
        res = {}
        for v in variants:
            sc = np.concatenate(scores[v])
            res[v] = dict(nll=nll[v] / n, aurc=aurc_mae(e, sc), mae=float(e.mean()),
                          mae80=float(np.sort(e[np.argsort(sc)][: int(0.8 * len(e))]).mean()))
        res["oracle_aurc"] = aurc_mae(e, e)
        return res

    best = {v: 1e9 for v in variants}
    it = 0
    rpath = os.path.join(out, "resume.pt")
    if os.path.exists(rpath):  # auto-resume (overrides the freshly estimated input normalization too)
        ck = torch.load(rpath, map_location="cpu", weights_only=False)
        for v in variants:
            heads[v].load_state_dict(ck["heads"][v]); opts[v].load_state_dict(ck["opts"][v])
            scheds[v].load_state_dict(ck["scheds"][v])
        it, best = ck["it"], ck["best"]
        print(f"RESUMED from it {it}", flush=True)
    it0 = it
    log = open(os.path.join(out, "log.jsonl"), "a")
    t0 = time.time()
    run = {v: 0.0 for v in variants}
    while it < a.iters:
        for b in tl:
            o = frozen_step(b, tr, models, mean, std, dev, a.rank, need_evid, evid_mode=a.evid_mode, need_remask=need_rm, evid_specs=specs, need_tta=need_tta)
            r = o["xhat"] - o["x"]
            for v in variants:
                s = heads[v](inputs(o, v))
                loss = gaussian_nll(s, r, o["T"])
                opts[v].zero_grad(set_to_none=True)
                loss.backward()
                opts[v].step(); scheds[v].step()
                run[v] += loss.item()
            it += 1
            if it % 100 == 0:
                print(f"it {it} {(time.time() - t0) / max(it - it0, 1):.3f}s/it " +
                      " ".join(f"{v}={run[v] / 100:.4f}" for v in variants), flush=True)
                run = {v: 0.0 for v in variants}
            if it % a.eval_every == 0 or it == a.iters:
                res = evaluate()
                res["it"] = it
                log.write(json.dumps(res) + "\n"); log.flush()
                print("DEV it", it, " | ".join(f"{v}: nll={res[v]['nll']:.4f} aurc={res[v]['aurc']:.5f} "
                                               f"mae80={res[v]['mae80']:.5f}" for v in variants),
                      f"| oracle {res['oracle_aurc']:.5f}", flush=True)
                for v in variants:
                    if res[v]["nll"] < best[v]:
                        best[v] = res[v]["nll"]
                        torch.save(dict(state=heads[v].state_dict(), cin=heads[v].cin, it=it, dev=res[v],
                                        arch=head_arch(base[v])),
                                   os.path.join(out, f"head_{v}.pt"))
            if it % 500 == 0:
                torch.save(dict(heads={v: heads[v].state_dict() for v in variants},
                                opts={v: opts[v].state_dict() for v in variants},
                                scheds={v: scheds[v].state_dict() for v in variants}, it=it, best=best), rpath + ".tmp")
                os.replace(rpath + ".tmp", rpath)
            if it >= a.iters:
                break
    print("done")


if __name__ == "__main__":
    main()
