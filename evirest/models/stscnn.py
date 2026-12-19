"""STS-CNN (Zhang et al., IEEE TGRS 2018, "Missing data reconstruction in remote sensing image with a
unified spatial-temporal-spectral deep convolutional neural network"), re-implemented for the
same-acquisition SWIR-gap setting.

Faithful elements (paper Sec. III-C, Figs. 3-8): two inputs -- y1 = band(s) with missing data, y2 = intact
auxiliary spectral bands -- each through a 3x3 conv to 30 maps, concatenated (60); multi-scale feature
extraction (3x3, 5x5, 7x7 convs, 20 maps each -> 60); dilated 3x3 convs with dilation factors 1,2,3,2,1
(60 maps, ReLU); skip connection of the fused features; residual output added to y1 ("boosting" of
spatial information). Adaptations (documented): y1 carries the two SWIR bands plus their availability
masks (the paper's mask enters through the residual target); y2 carries the seven guidance bands plus
masks; trained with our band-balanced Huber loss / optimizer / iteration budget for a matched comparison.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class STSCNN(nn.Module):
    def __init__(self, nb=9, n_swir=2, ch=60, extra_layers=4):
        super().__init__()
        ng = nb - n_swir
        self.n_swir, self.ng = n_swir, ng
        self.in1 = nn.Conv2d(2 * n_swir, ch // 2, 3, padding=1)   # y1: SWIR + masks
        self.in2 = nn.Conv2d(2 * ng, ch // 2, 3, padding=1)       # y2: guidance + masks
        self.ms = nn.ModuleList([nn.Conv2d(ch, ch // 3, k, padding=k // 2) for k in (3, 5, 7)])
        self.dil = nn.ModuleList([nn.Conv2d(ch, ch, 3, padding=d, dilation=d) for d in (1, 2, 3, 2, 1)])
        self.plain = nn.ModuleList([nn.Conv2d(ch, ch, 3, padding=1) for _ in range(extra_layers)])
        self.out = nn.Conv2d(ch, n_swir, 3, padding=1)
        self.feat_dim = ch

    def forward(self, inp, return_feat=False):
        nb = self.n_swir + self.ng
        vals, masks = inp[:, :nb], inp[:, nb:]
        y1 = torch.cat([vals[:, self.ng:], masks[:, self.ng:]], 1)
        y2 = torch.cat([vals[:, :self.ng], masks[:, :self.ng]], 1)
        h = torch.cat([F.relu(self.in1(y1)), F.relu(self.in2(y2))], 1)
        h = torch.cat([F.relu(c(h)) for c in self.ms], 1)
        h0 = h
        for c in self.dil:
            h = F.relu(c(h))
        h = h + h0
        for c in self.plain:
            h = F.relu(c(h))
        feat = h
        y = vals[:, self.ng:] + self.out(h)  # residual added to input 1 (0 placeholder at gaps)
        return (y, feat) if return_feat else y
