"""Mask-geometry features (no reflectance information).

Per SWIR band b: hidden indicator, log distance to nearest available sample of b,
log run-length of the hidden segment along rows / columns (gap-width proxies), observed
fraction of b in 5/17/65-pixel windows, hidden indicator of the other SWIR band
(band-set identity), and guidance availability fraction (17-pixel window).
Computed per chip in numpy (DataLoader workers), cropped to the central region.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

from ..config import SWIR, NB

REGION0, REGION = 64, 128
GEOM_NAMES = ["hidden", "log_dist", "log_run_row", "log_run_col", "frac5", "frac17", "frac65", "other_hidden",
              "guide_frac17"]


TEX_SCALES = (5, 17)


def texture_features(x, M, mean, std, guide, r0=64, r1=192):
    """Local texture of the available guidance bands: log local std of standardized reflectance at TEX_SCALES
    (availability-weighted). x [B,NB,H,W], M availability. Returns [B, len(TEX_SCALES)*len(guide), r1-r0, r1-r0]."""
    import torch
    import torch.nn.functional as F
    z = (x[:, guide] - mean[guide].view(1, -1, 1, 1)) / std[guide].view(1, -1, 1, 1)
    m = M[:, guide].float()
    z = z * m
    out = []
    for k in TEX_SCALES:
        n = F.avg_pool2d(m, k, 1, k // 2).clamp_min(1e-6)
        mu = F.avg_pool2d(z, k, 1, k // 2) / n
        var = (F.avg_pool2d(z * z, k, 1, k // 2) / n - mu * mu).clamp_min(0)
        out.append(torch.log(var.sqrt() + 1e-3))
    return torch.cat(out, 1)[..., r0:r1, r0:r1]


def runlen(m):
    """Length of the run of True values containing each element along the last axis (0 if False)."""
    L = m.shape[-1]
    prev = np.concatenate([np.zeros_like(m[..., :1]), m[..., :-1]], -1)
    starts = m & ~prev
    rid = np.cumsum(starts, -1)
    rows = np.arange(int(np.prod(m.shape[:-1]))).reshape(m.shape[:-1] + (1,))
    gid = np.where(m, rid + rows * (L + 1), 0)
    cnt = np.bincount(gid.ravel(), minlength=1)
    cnt[0] = 0
    return cnt[gid].astype(np.float32)


def geometry_compact(sw):
    """CPU part (DataLoader worker): sw [2,H,W] bool SWIR availability -> uint16 [3,2,128,128]
    = (8 x EDT distance to nearest available sample [fixed point], hidden run length along rows,
    along cols), cropped to the region. Distance capped at 1024 px (also used when a band is fully missing)."""
    hid = ~sw
    out = np.zeros((3, 2) + sw.shape[1:], np.uint16)
    for b in range(2):
        h = hid[b]
        if h.any():
            out[0, b] = np.rint(8 * np.minimum(distance_transform_edt(h), 1024)) if sw[b].any() else 8 * 1024
            out[1, b] = runlen(h)
            out[2, b] = runlen(h.T).T
    return out[..., REGION0:REGION0 + REGION, REGION0:REGION0 + REGION]


def _frac_t(a, k):
    return F.avg_pool2d(a, k, 1, k // 2, count_include_pad=False)


def geometry_from_compact(comp, sw, guide):
    """GPU part. comp [B,3,2,128,128] uint16-as-int; sw [B,2,H,W] bool SWIR availability (full chip);
    guide [B,H,W] bool guidance availability -> [B,2,9,128,128] float32."""
    R = slice(REGION0, REGION0 + REGION)
    swf = sw.float()
    hid = 1.0 - swf[..., R, R]
    comp = comp.float()
    fr = [_frac_t(swf, k)[..., R, R] for k in (5, 17, 65)]
    g17 = _frac_t(guide.float()[:, None], 17)[..., R, R]
    feats = torch.stack([
        hid, torch.log1p(comp[:, 0] / 8), torch.log1p(comp[:, 1]), torch.log1p(comp[:, 2]),
        fr[0], fr[1], fr[2], hid.flip(1), g17.expand(-1, 2, -1, -1)], 2)
    return feats


def geometry_features(M):
    """Batch wrapper from availability M [B,NB,H,W] bool (any device) -> [B,2,9,128,128] on M.device."""
    Mc = M.cpu().numpy()
    comp = np.stack([geometry_compact(Mc[i, SWIR]) for i in range(Mc.shape[0])]).astype(np.int32)
    return geometry_from_compact(torch.from_numpy(comp).to(M.device), M[:, SWIR], M[:, :NB - 2].all(1))
