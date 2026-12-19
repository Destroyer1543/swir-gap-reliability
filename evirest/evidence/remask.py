"""Acquisition-level predictor audit by re-masking (development extension).

The spectral audit (local.py) tests a local linear model on nearby complete spectra; it does
not reproduce the spatial-gap problem. Here the actual gap pattern T is translated by fixed
offsets onto pixels whose SWIR values ARE available, those pixels are additionally hidden,
and the frozen point predictor is re-run. Its errors on the pseudo-gaps are measured against
the available (observed) values only, then aggregated locally per band.

No hidden reference value is used: pseudo-gap pixels are observed in the acquisition, and the
re-run input contains only available values.
"""
import torch
import torch.nn.functional as F

SHIFTS = [(16, 16), (-16, -16), (24, -8)]
SCALES = (33, 65, 129)
REMASK_NAMES = ["log_rm_mae33", "log_rm_mae65", "log_rm_mae129", "rm_density65", "rm_fail65"]


@torch.no_grad()
def remask_audit(model, x, M, T, swir, shifts=SHIFTS, r0=64, r1=192):
    """x [B,NB,H,W], M availability, T [B,2,H,W] real hidden targets (full chip).
    Returns features [B,2,len(REMASK_NAMES),r1-r0,r1-r0]."""
    E = torch.zeros_like(T, dtype=torch.float32)
    C = torch.zeros_like(T, dtype=torch.float32)
    Msw = M[:, swir]
    for dy, dx in shifts:
        P = Msw & torch.roll(T, shifts=(dy, dx), dims=(-2, -1))  # pseudo-gaps on available pixels
        if not P.any():
            continue
        M2 = M.clone()
        M2[:, swir] = Msw & ~P
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, prop = model(x, M2)
        err = (prop.float() - x[:, swir]).abs()
        E += err * P
        C += P.float()
    feats, dens, fail = [], None, None
    for k in SCALES:
        e = F.avg_pool2d(E, k, 1, k // 2, count_include_pad=False)
        c = F.avg_pool2d(C, k, 1, k // 2, count_include_pad=False)
        ok = c * k * k >= 5  # at least 5 pseudo-gap samples in the window
        feats.append(torch.where(ok, torch.log(e / c.clamp_min(1e-9) + 1e-4), torch.zeros_like(e)))
        if k == 65:
            dens, fail = c, (~ok).float()
    out = torch.stack(feats + [dens, fail], 2)  # [B,2,5,H,W]
    return out[..., r0:r1, r0:r1]
