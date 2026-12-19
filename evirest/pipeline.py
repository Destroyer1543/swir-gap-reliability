"""Shared frozen-inference step: point predictions, U-Net features, ensemble spread, evidence."""
import os
import torch

from .models.reconstructor import Reconstructor, build_masks
from .evidence.local import local_evidence
from .data.dataset import get_stats, fetch_x
from .config import SWIR, NIR, RED

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R0, R1 = 64, 192


_GM = {}


def load_global_model(rank, dev):
    """Training-global spectral model (fit split) for the 'global statistics' ablation."""
    import numpy as np
    key = str(dev)
    if key not in _GM:
        from .config import INDEX_SUFFIX
        z = np.load(os.path.join(ROOT, "data", "manifest", f"global_ref{INDEX_SUFFIX}.npz"))
        _GM[key] = {k: torch.tensor(z[k], device=dev) for k in z.files}
    return _GM[key]


def load_point(name, dev, which="best"):
    ck = torch.load(os.path.join(ROOT, "runs", name, f"{which}.pt"), map_location="cpu", weights_only=False)
    mean, std = get_stats()
    ch = tuple(int(c) for c in ck["args"]["ch"].split(","))
    arch = ck["args"].get("arch", "unet")
    m = Reconstructor(mean, std, arch=arch, **({} if arch == "stscnn" else dict(ch=ch)))
    m.load_state_dict(ck["model"])
    return m.to(dev).eval()


@torch.no_grad()
def tta_spread(model, x, M, r0=R0, r1=R1):
    """Equal-budget comparator: SD of the point predictor over the 8 dihedral transforms of (x, M), mapped back."""
    preds = []
    for k in range(4):
        for fl in (0, 1):
            xt, Mt = torch.rot90(x, k, (-2, -1)), torch.rot90(M, k, (-2, -1))
            if fl:
                xt, Mt = xt.flip(-1), Mt.flip(-1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, p = model(xt, Mt)
            p = p.float()
            if fl:
                p = p.flip(-1)
            preds.append(torch.rot90(p, -k, (-2, -1))[..., r0:r1, r0:r1])
    return torch.stack(preds).std(0)


@torch.no_grad()
def frozen_step(batch, store, models, mean, std, dev, rank=3, need_evid=True, drop_bands=(), evid_mode="local",
                need_remask=False, evid_specs=(), need_tta=False):
    """models: list of Reconstructors; models[0] is THE fixed point predictor.
    drop_bands: guidance bands made unavailable everywhere (evidence-removal experiments)."""
    x, v, d = fetch_x(batch, store, dev), batch["v"].to(dev), batch["d"].to(dev)
    M, T = build_masks(v, d, batch["vb"].to(dev) if "vb" in batch else None)
    if drop_bands:
        M[:, list(drop_bands)] = False
    if "dguide" in batch:  # all-band gaps: guidance bands hidden too (never targets)
        M[:, :M.shape[1] - 2] &= batch["dguide"].to(dev)[:, None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        xhat, prop, feat = models[0](x, M, return_feat=True)
        props = [prop.float()]
        for m in models[1:]:
            props.append(m(x, M)[1].float())
    out = dict(
        x=x[:, SWIR, R0:R1, R0:R1], nir=x[:, NIR, R0:R1, R0:R1], red=x[:, RED, R0:R1, R0:R1],
        xhat=xhat[:, :, R0:R1, R0:R1].float(), T=T[:, :, R0:R1, R0:R1],
        h=feat[:, :, R0:R1, R0:R1].float(),
    )
    if len(models) > 1:
        P = torch.stack(props)[:, :, :, R0:R1, R0:R1]
        out["ens_std"] = P.std(0)
        out["ens_mean"] = torch.where(M[:, SWIR, R0:R1, R0:R1], x[:, SWIR, R0:R1, R0:R1], P.mean(0))
    if need_evid:
        gm = None
        if evid_mode == "global":
            gm = load_global_model(rank, dev)
        ev = local_evidence(x, M, mean, std, prop=prop.float(), rank=rank, absent=tuple(drop_bands), global_model=gm)
        out.update(evid=ev["feats"], local=ev["local"], ridge=ev["ridge"], fail=ev["fail"])
    # additional evidence configurations (development: several ranks / global statistics on one batch)
    out["evid_sets"] = {}
    for mode, rk in evid_specs:
        gm = load_global_model(rk, dev) if mode == "g" else None
        out["evid_sets"][(mode, rk)] = local_evidence(x, M, mean, std, prop=prop.float(), rank=rk,
                                                      absent=tuple(drop_bands), global_model=gm)["feats"]
    if need_tta:
        out["tta_std"] = tta_spread(models[0], x, M)
    from .evidence.geometry import texture_features
    out["tex"] = texture_features(x.float(), M, mean, std, list(range(M.shape[1] - 2)))
    if need_remask:
        from .evidence.remask import remask_audit
        out["remask"] = remask_audit(models[0], x, M, T, SWIR)
    if drop_bands:
        from .evidence.geometry import geometry_features
        out["geom"] = geometry_features(M)
    elif "geomc" in batch:
        from .evidence.geometry import geometry_from_compact
        comp = batch["geomc"].to(dev).int()
        out["geom"] = geometry_from_compact(comp, M[:, SWIR], M[:, :M.shape[1] - 2].all(1))
    return out
