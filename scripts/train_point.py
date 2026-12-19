"""Train the masked U-Net point reconstructor on the fit split; select by dev SWIR RMSE."""
import argparse, json, os, time, math
import numpy as np
import torch
from torch.utils.data import DataLoader

from evirest.data.dataset import ChipStore, MaskedChips, get_stats, fetch_x
from evirest.data import gaps
from evirest.models.reconstructor import Reconstructor, build_masks, point_loss
from evirest.config import SWIR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@torch.no_grad()
def evaluate(model, loader, dev, store):
    model.eval()
    se = torch.zeros(2, device=dev, dtype=torch.float64)
    ae = torch.zeros(2, device=dev, dtype=torch.float64)
    n = torch.zeros(2, device=dev, dtype=torch.float64)
    for b in loader:
        x, v, d = fetch_x(b, store, dev), b["v"].to(dev), b["d"].to(dev)
        M, T = build_masks(v, d, b["vb"].to(dev) if "vb" in b else None)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xhat, prop = model(x, M)
        r = (xhat - x[:, SWIR]).double()
        T = T[..., 64:192, 64:192]
        r = r[..., 64:192, 64:192]
        se += (r ** 2 * T).sum((0, 2, 3))
        ae += (r.abs() * T).sum((0, 2, 3))
        n += T.sum((0, 2, 3))
    model.train()
    rmse = (se / n).sqrt().cpu().numpy()
    mae = (ae / n).cpu().numpy()
    return dict(rmse_b11=float(rmse[0]), rmse_b12=float(rmse[1]), rmse=float(rmse.mean()),
                mae_b11=float(mae[0]), mae_b12=float(mae[1]), mae=float(mae.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--iters", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--ch", type=str, default="32,64,128,256")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--train_splits", type=str, default="fit")
    ap.add_argument("--ckpt_every", type=int, default=1000, help="full-state resume checkpoint period")
    ap.add_argument("--spec", default="primary", help="training/dev mask mixture: primary | broad")
    ap.add_argument("--real_mix", action="store_true", help="MODIS: mix the chip's real Aqua b6 dead-detector pattern (p=0.5)")
    ap.add_argument("--real_mask", default=None, help="MaskedChips real_mask for training/dev (e.g. mix_pseudo)")
    ap.add_argument("--arch", default="unet", help="unet | stscnn")
    ap.add_argument("--init", default=None, help="initialize weights from runs/<init>/best.pt (fine-tuning)")
    a = ap.parse_args()
    rmask = a.real_mask or ("mix_swir1" if a.real_mix else None)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = os.path.join(ROOT, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "args.json"), "w"), indent=1)
    from evirest.provenance import record
    record(out, "train", __file__, vars(a))
    dev = torch.device("cuda")
    mean, std = get_stats()
    fit = ChipStore(a.train_splits.split(","))
    dv = ChipStore(["dev"])
    print(f"fit chips {len(fit)} groups {fit.df.group_id.nunique()} | dev chips {len(dv)}", flush=True)
    tl = DataLoader(MaskedChips(fit, gaps.SPECS[a.spec], augment=True, real_mask=rmask), batch_size=a.bs, shuffle=True,
                    num_workers=a.workers, drop_last=True, persistent_workers=True,
                    worker_init_fn=lambda w: np.random.seed(a.seed * 1000 + w))
    dl = DataLoader(MaskedChips(dv, gaps.SPECS[a.spec], seed_base=10_000_000, real_mask=rmask), batch_size=64,
                    num_workers=a.workers)
    model = Reconstructor(mean, std, arch=a.arch, **({} if a.arch == "stscnn" else
                                                       dict(ch=tuple(int(c) for c in a.ch.split(","))))).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"params {nparam / 1e6:.2f}M", flush=True)
    cmodel = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * min(i, a.iters) / a.iters)))
    std_t = torch.as_tensor(std, device=dev)
    it, best, t0 = 0, 1e9, time.time()
    rpath = os.path.join(out, "resume.pt")
    if os.path.exists(rpath):  # auto-resume after an external kill
        ck = torch.load(rpath, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        it, best = ck["it"], ck["best"]
        print(f"RESUMED from it {it} (best {best})", flush=True)
    elif a.init and not os.path.exists(os.path.join(out, "last.pt")):
        model.load_state_dict(torch.load(os.path.join(ROOT, "runs", a.init, "best.pt"), map_location="cpu",
                                         weights_only=False)["model"])
        print(f"initialized from {a.init}", flush=True)
    elif os.path.exists(os.path.join(out, "last.pt")):  # legacy: weights only, fresh optimizer moments
        ck = torch.load(os.path.join(out, "last.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); it = ck["it"]
        best = torch.load(os.path.join(out, "best.pt"), map_location="cpu", weights_only=False)["dev"]["rmse"]
        for _ in range(it):
            sched.step()
        print(f"RESUMED (weights only) from it {it}", flush=True)
    t0 = time.time() - 1e-9
    it0 = it
    log = open(os.path.join(out, "log.jsonl"), "a")
    run_loss = 0.0
    while it < a.iters:
        for b in tl:
            x, v, d = fetch_x(b, fit, dev), b["v"].to(dev), b["d"].to(dev)
            M, T = build_masks(v, d, b["vb"].to(dev) if "vb" in b else None)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                xhat, prop = cmodel(x, M)
            loss = point_loss(prop.float(), x, T, std_t, a.delta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += loss.item()
            it += 1
            if it % 200 == 0:
                print(f"it {it} loss {run_loss / 200:.5f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{(time.time() - t0) / max(it - it0, 1):.3f}s/it", flush=True)
                run_loss = 0.0
            if it % a.eval_every == 0 or it == a.iters:
                r = evaluate(cmodel, dl, dev, dv)
                r.update(it=it, time=time.time() - t0)
                log.write(json.dumps(r) + "\n"); log.flush()
                print("DEV", json.dumps(r), flush=True)
                torch.save(dict(model=model.state_dict(), it=it, args=vars(a), dev=r), os.path.join(out, "last.pt"))
                if r["rmse"] < best:
                    best = r["rmse"]
                    torch.save(dict(model=model.state_dict(), it=it, args=vars(a), dev=r), os.path.join(out, "best.pt"))
            if it % a.ckpt_every == 0 or it % a.eval_every == 0:
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), it=it,
                                best=best), rpath + ".tmp")
                os.replace(rpath + ".tmp", rpath)
            if it >= a.iters:
                break
    print("done best dev rmse", best)


if __name__ == "__main__":
    main()
