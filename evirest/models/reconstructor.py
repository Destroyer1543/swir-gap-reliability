"""Masked residual U-Net point reconstructor for B11/B12 with exact projection."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import SWIR, NB


def build_masks(v, d, vb=None):
    """v: [B,H,W] validity, d: [B,2,H,W] retained SWIR, vb: optional [B,2,H,W] per-SWIR-band validity
    (e.g. Aqua MODIS band-6 dead detectors: unavailable input, never a target).
    Returns M [B,NB,H,W] (available inputs) and T [B,2,H,W] (hidden targets with reference)."""
    B, H, W = v.shape
    M = v[:, None].expand(B, NB, H, W).clone()
    vs = v[:, None] if vb is None else (v[:, None] & vb)
    M[:, SWIR] = vs & d
    T = vs & ~d
    return M, T


def normalize_inputs(x, M, mean, std):
    """Placeholder zero (in normalized units) where unavailable; Boolean selection, not multiplication."""
    xn = (x - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)
    xn = torch.where(M, xn, torch.zeros_like(xn))
    return torch.cat([xn, M.float()], 1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, cin=18, cout=2, ch=(32, 64, 128, 256), nblocks=2):
        super().__init__()
        self.inp = nn.Conv2d(cin, ch[0], 3, padding=1)
        self.down = nn.ModuleList()
        self.pool = nn.ModuleList()
        c = ch[0]
        skips = []
        for i, co in enumerate(ch):
            blocks = nn.ModuleList()
            for _ in range(nblocks):
                blocks.append(ResBlock(c, co)); c = co
            self.down.append(blocks)
            skips.append(c)
            if i < len(ch) - 1:
                self.pool.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
        self.mid = nn.Sequential(ResBlock(c, c), ResBlock(c, c))
        self.up = nn.ModuleList()
        self.upconv = nn.ModuleList()
        for i in reversed(range(len(ch))):
            blocks = nn.ModuleList()
            for k in range(nblocks):
                blocks.append(ResBlock(c + (skips[i] if k == 0 else 0), ch[i])); c = ch[i]
            self.up.append(blocks)
            if i > 0:
                self.upconv.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                                 nn.Conv2d(c, ch[i - 1], 3, padding=1)))
                c = ch[i - 1]
        self.out_norm = nn.GroupNorm(8, c)
        self.out = nn.Conv2d(c, cout, 1)
        self.feat_dim = c

    def forward(self, x, return_feat=False):
        h = self.inp(x)
        hs = []
        for i, blocks in enumerate(self.down):
            for b in blocks:
                h = b(h)
            hs.append(h)
            if i < len(self.pool):
                h = self.pool[i](h)
        h = self.mid(h)
        for j, blocks in enumerate(self.up):
            i = len(self.down) - 1 - j
            h = torch.cat([h, hs[i]], 1)
            for b in blocks:
                h = b(h)
            if j < len(self.upconv):
                h = self.upconv[j](h)
        feat = F.silu(self.out_norm(h))
        y = self.out(feat)
        return (y, feat) if return_feat else y


class Reconstructor(nn.Module):
    """Wraps the U-Net with normalization and exact projection of available SWIR values."""

    def __init__(self, mean, std, arch="unet", **kw):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        if arch == "stscnn":
            from .stscnn import STSCNN
            self.net = STSCNN(nb=len(mean))
        else:
            self.net = UNet(cin=2 * len(mean), **kw)

    def forward(self, x, M, return_feat=False):
        inp = normalize_inputs(x, M, self.mean, self.std)
        out = self.net(inp, return_feat=return_feat)
        y, feat = out if return_feat else (out, None)
        s = self.std[SWIR].view(1, 2, 1, 1)
        mu = self.mean[SWIR].view(1, 2, 1, 1)
        # predict residual w.r.t. band mean in normalized units -> physical units
        prop = y.float() * s + mu
        xhat = torch.where(M[:, SWIR], x[:, SWIR], prop)  # exact copy of available values
        return (xhat, prop, feat) if return_feat else (xhat, prop)


def point_loss(prop, x, T, std, delta=0.1):
    """Band-balanced Huber on hidden SWIR, residuals scaled by training band std."""
    s = std[SWIR].view(1, 2, 1, 1)
    r = (prop - x[:, SWIR]) / s
    h = F.huber_loss(r, torch.zeros_like(r), reduction="none", delta=delta)
    losses = []
    for b in range(2):
        n = T[:, b].sum()
        if n > 0:
            losses.append((h[:, b] * T[:, b]).sum() / n)
    return torch.stack(losses).mean() if losses else prop.sum() * 0


if __name__ == "__main__":
    m = Reconstructor(torch.zeros(NB), torch.ones(NB))
    print(sum(p.numel() for p in m.parameters()) / 1e6, "M params")
    x = torch.randn(2, NB, 256, 256)
    M = torch.ones(2, NB, 256, 256, dtype=torch.bool)
    print(m(x, M)[0].shape)
