"""Joint mean-variance comparator (RESEARCH.md §1.4i): the point U-Net with two extra per-band sigma outputs, the whole
network fine-tuned jointly with Gaussian NLL on hidden SWIR entries (the learned-uncertainty mechanism of UnCRtainTS in
the single-scene setting). Initialized from a trained point model (mean channels copied, sigma channels zero weights,
bias softplus^-1(0.05)); dev checkpoint selection by NLL. New script only: evirest compute modules are not modified.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from evirest.data.dataset import ChipStore, MaskedChips, get_stats, fetch_x
from evirest.data import gaps
from evirest.models.reconstructor import Reconstructor, build_masks, normalize_inputs
from evirest.models.scale import gaussian_nll
from evirest.config import SWIR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMIN = 0.005  # sigma floor in band-std units, as the scale heads


class JointReconstructor(nn.Module):
    """Reconstructor whose U-Net outputs [mean residual (2), sigma pre-activation (2)]."""

    def __init__(self, mean, std, ch=(32, 64, 128, 256)):
        super().__init__()
        self.base = Reconstructor(mean, std, ch=ch)
        old = self.base.net.out
        new = nn.Conv2d(old.in_channels, 4, 1)
        with torch.no_grad():
            new.weight.zero_(); new.bias.fill_(math.log(math.expm1(0.05)))
            new.weight[:2].copy_(old.weight); new.bias[:2].copy_(old.bias)
        self.base.net.out = new

    def forward(self, x, M):
        b = self.base
        y = b.net(normalize_inputs(x, M, b.mean, b.std)).float()
        s = b.std[SWIR].view(1, 2, 1, 1)
        mu = y[:, :2] * s + b.mean[SWIR].view(1, 2, 1, 1)
        sigma = s * (SMIN + F.softplus(y[:, 2:]))
        xhat = torch.where(M[:, SWIR], x[:, SWIR], mu)
        return xhat, mu, sigma


def load_joint(name, dev, which="best"):
    ck = torch.load(os.path.join(ROOT, "runs", name, f"{which}.pt"), map_location="cpu", weights_only=False)
    mean, std = get_stats()
    m = JointReconstructor(mean, std, ch=tuple(int(c) for c in ck["ch"].split(",")))
    m.load_state_dict(ck["model"])
    return m.to(dev).eval()


@torch.no_grad()
def evaluate(model, loader, dev, store):
    model.eval()
    nll, ae, n = 0.0, 0.0, 0.0
    for b in loader:
        x, v, d = fetch_x(b, store, dev), b["v"].to(dev), b["d"].to(dev)
        M, T = build_masks(v, d, b["vb"].to(dev) if "vb" in b else None)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, mu, sigma = model(x, M)
        T = T[..., 64:192, 64:192].float()
        r = (mu - x[:, SWIR]).float()[..., 64:192, 64:192]
        sg = sigma.float()[..., 64:192, 64:192]
        k = T.sum().item()
        nll += gaussian_nll(sg, r, T).item() * k
        ae += (r.abs() * T).sum().item()
        n += k
    model.train()
    return dict(nll=nll / n, mae=ae / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", required=True, help="trained point model under runs/<init>/best.pt")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--spec", default="primary")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = os.path.join(ROOT, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "args.json"), "w"), indent=1)
    from evirest.provenance import record
    record(out, "train", __file__, vars(a))
    dev = torch.device("cuda")
    mean, std = get_stats()
    ick = torch.load(os.path.join(ROOT, "runs", a.init, "best.pt"), map_location="cpu", weights_only=False)
    ch = ick["args"]["ch"]
    fit, dv = ChipStore(["fit"]), ChipStore(["dev"])
    tl = DataLoader(MaskedChips(fit, gaps.SPECS[a.spec], augment=True), batch_size=a.bs, shuffle=True, num_workers=a.workers,
                    drop_last=True, persistent_workers=True, worker_init_fn=lambda w: np.random.seed(a.seed * 1000 + w))
    dl = DataLoader(MaskedChips(dv, gaps.SPECS[a.spec], seed_base=10_000_000), batch_size=64, num_workers=a.workers)
    model = JointReconstructor(mean, std, ch=tuple(int(c) for c in ch.split(","))).to(dev)
    rpath = os.path.join(out, "resume.pt")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(i, a.iters) / a.iters)))
    it, best = 0, 1e9
    if os.path.exists(rpath):  # auto-resume after an external kill (weights, optimizer, scheduler; not loader state)
        ck = torch.load(rpath, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        it, best = ck["it"], ck["best"]
        print(f"RESUMED from it {it} (best {best})", flush=True)
    else:
        sd = {k[len("net."):]: v for k, v in ick["model"].items() if k.startswith("net.") and not k.startswith("net.out.")}
        missing = model.base.net.load_state_dict(sd, strict=False)
        assert set(missing.missing_keys) == {"out.weight", "out.bias"}, missing
        with torch.no_grad():
            model.base.net.out.weight[:2].copy_(ick["model"]["net.out.weight"]); model.base.net.out.bias[:2].copy_(ick["model"]["net.out.bias"])
        print(f"initialized from {a.init}", flush=True)
    cmodel = torch.compile(model)
    log = open(os.path.join(out, "log.jsonl"), "a")
    t0, it0, run = time.time(), it, 0.0
    while it < a.iters:
        for b in tl:
            x, v, d = fetch_x(b, fit, dev), b["v"].to(dev), b["d"].to(dev)
            M, T = build_masks(v, d, b["vb"].to(dev) if "vb" in b else None)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, mu, sigma = cmodel(x, M)
            loss = gaussian_nll(sigma.float(), (mu - x[:, SWIR]).float(), T.float())  # joint: gradients reach mean and sigma
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            run += loss.item(); it += 1
            if it % 200 == 0:
                print(f"it {it} nll {run / 200:.4f} lr {sched.get_last_lr()[0]:.2e} {(time.time() - t0) / max(it - it0, 1):.3f}s/it", flush=True)
                run = 0.0
            if it % a.eval_every == 0 or it == a.iters:
                r = evaluate(cmodel, dl, dev, dv)
                r.update(it=it)
                log.write(json.dumps(r) + "\n"); log.flush()
                print("DEV", json.dumps(r), flush=True)
                state = dict(model=model.state_dict(), it=it, args=vars(a), ch=ch, dev=r)
                torch.save(state, os.path.join(out, "last.pt"))
                if r["nll"] < best:
                    best = r["nll"]
                    torch.save(state, os.path.join(out, "best.pt"))
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), it=it, best=best),
                           rpath + ".tmp")
                os.replace(rpath + ".tmp", rpath)
            if it >= a.iters:
                break
    print("done best dev nll", best)


if __name__ == "__main__":
    main()
