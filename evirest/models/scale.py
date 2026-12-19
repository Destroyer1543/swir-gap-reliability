"""Matched reliability (error-scale) heads.

Every variant uses the same head architecture; only the input channel set differs (the
first 1x1 projection absorbs the input width), so capacity is matched up to the first
layer. Output: s = s_min + softplus(g(.)) per SWIR band, in reflectance units.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..evidence.local import FEATURE_NAMES
from ..evidence.geometry import GEOM_NAMES
from ..evidence.remask import REMASK_NAMES
from ..evidence.geometry import TEX_SCALES
from ..config import GUIDE

COND = ["log_var_model", "log_R", "log_sv_min", "log_sv_max", "log_nfit", "expl_var", "log_resid_energy", "fail"]
AUDIT = ["log_audit_med", "log_audit_q90", "audit_bias", "log_naud", "support_dist", "fail"]
DIS = ["disagree"]
ALL_EVID = FEATURE_NAMES

# variant -> (use unet features, geometry?, evidence feature names, use ensemble spread, use re-mask audit)
VARIANTS = {
    "const": (False, False, [], False, False),
    "geom": (False, True, [], False, False),
    "feat": (True, True, [], False, False),
    "evid": (True, True, ALL_EVID, False, False),
    "evid_nofeat": (False, True, ALL_EVID, False, False),
    "cond": (True, True, COND, False, False),
    "audit": (True, True, AUDIT, False, False),
    "dis": (True, True, DIS, False, False),
    "cond_audit": (True, True, sorted(set(COND + AUDIT), key=FEATURE_NAMES.index), False, False),
    "feat_ens": (True, True, [], True, False),
    "evid_ens": (True, True, ALL_EVID, True, False),
    "feat_rm": (True, True, [], False, True),
    "evid_rm": (True, True, ALL_EVID, False, True),
    "evid_rm_ens": (True, True, ALL_EVID, True, True),
    # review competitors (F4): re-masking alone, distance-to-support + local texture, spatially adaptive
    # learned-feature head (wider, dilated: ~10x the receptive field), and evid_rm without U-Net features
    "rm": (False, True, [], False, True),
    "geom_tex": (False, True, [], False, False),
    "feat_wide": (True, True, [], False, False),
    "evid_rm_nofeat": (False, True, ALL_EVID, False, True),
    # equal-inference-budget comparator: test-time-augmentation spread (8 dihedral U-Net passes)
    "tta": (False, True, [], False, False),
    "feat_tta": (True, True, [], False, False),
}
TEX_VARIANTS = {"geom_tex"}
TTA_VARIANTS = {"tta", "feat_tta"}
ARCH = {"feat_wide": dict(width=96, depth=6, dilations=(1, 2, 4, 8, 16, 1))}


def head_arch(variant):
    return ARCH.get(variant, {})


def parse_variant(name):
    """'evid@r4' -> ('evid', ('r', 4)); 'evid@g3' -> global statistics rank 3; 'feat' -> ('feat', None)."""
    if "@" not in name:
        return name, None
    base, spec = name.split("@")
    return base, (spec[0], int(spec[1:]))


def assemble(variant, h, geom, evid, ens=None, remask=None, tex=None, tta=None):
    """h [B,Ch,128,128] U-Net feats; geom [B,2,G,128,128]; evid [B,2,E,128,128]; ens [B,2,128,128];
    remask [B,2,R,128,128]; tex [B,T,128,128] guidance-band texture."""
    use_h, use_g, ev_names, use_ens, use_rm = VARIANTS[variant]
    parts = []
    if variant in TEX_VARIANTS:
        parts.append(tex)
    if variant in TTA_VARIANTS:
        parts.append(torch.log(tta + 1e-4))
    if use_h:
        parts.append(h)
    if use_g:
        parts.append(geom.flatten(1, 2))
    if ev_names:
        idx = [FEATURE_NAMES.index(n) for n in ev_names]
        parts.append(evid[:, :, idx].flatten(1, 2))
    if use_ens:
        parts.append(torch.log(ens + 1e-4))
    if use_rm:
        parts.append(remask.flatten(1, 2))
    if not parts:
        return torch.zeros(geom.shape[0], 0, geom.shape[-2], geom.shape[-1], device=geom.device)
    return torch.cat(parts, 1)


def n_inputs(variant, n_h):
    use_h, use_g, ev_names, use_ens, use_rm = VARIANTS[variant]
    n_tex = len(TEX_SCALES) * len(GUIDE) * (variant in TEX_VARIANTS) + 2 * (variant in TTA_VARIANTS)
    return n_h * use_h + 2 * len(GEOM_NAMES) * use_g + 2 * len(ev_names) + 2 * use_ens + 2 * len(REMASK_NAMES) * use_rm + n_tex


class ScaleHead(nn.Module):
    def __init__(self, cin, smin, width=64, depth=3, dilations=None):
        super().__init__()
        dilations = dilations or (1,) * depth
        self.cin = cin
        self.register_buffer("smin", torch.as_tensor(smin, dtype=torch.float32).view(1, 2, 1, 1))
        self.register_buffer("in_mean", torch.zeros(1, max(cin, 1), 1, 1))
        self.register_buffer("in_std", torch.ones(1, max(cin, 1), 1, 1))
        if cin > 0:
            self.inp = nn.Conv2d(cin, width, 1)
            layers = []
            for dl in dilations:
                layers += [nn.Conv2d(width, width, 3, padding=dl, dilation=dl), nn.GELU()]
            self.body = nn.Sequential(*layers)
            self.out = nn.Conv2d(width, 2, 1)
        else:
            self.bias = nn.Parameter(torch.zeros(1, 2, 1, 1))

    def set_norm(self, mean, std):
        if self.cin > 0:
            self.in_mean.copy_(mean.view(1, -1, 1, 1))
            self.in_std.copy_(std.clamp_min(1e-3).view(1, -1, 1, 1))

    def forward(self, z):
        if self.cin == 0:
            g = self.bias.expand(z.shape[0], 2, z.shape[-2], z.shape[-1])
        else:
            z = (z - self.in_mean) / self.in_std
            g = self.out(self.body(F.gelu(self.inp(z))))
        return self.smin + F.softplus(g - 4.0)  # offset: start near small scales


def gaussian_nll(s, r, T):
    """mean over hidden entries of log s + r^2 / (2 s^2)."""
    l = torch.log(s) + r ** 2 / (2 * s ** 2)
    return (l * T).sum() / T.sum().clamp_min(1)
