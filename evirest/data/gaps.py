"""Structured SWIR product-grid gap masks.

Masks are generated on the full 256x256 chip, independent of reflectance values, from a
seeded RNG. A mask is a bool array D[2, H, W] for (B11, B12): True = retained, False =
artificially hidden. Guidance bands are never hidden in the core task.

Families (plan Sec. 5):
  isolated  - i.i.d. missing samples at fraction f
  stripes   - full-length lines of width w along a map axis
  bursts    - interrupted line segments (length L, width w)
  wholeband - whole SWIR band(s) lost              (stress/OOD only)
  block2d   - large 2-D rectangular gaps           (stress/OOD only)
Band sets: b11 | b12 | same (both bands, identical) | displaced (B12 = B11 shifted).
"""
import numpy as np

H = W = 256
PIXEL_M = 20

PRIMARY = dict(  # fixed published mixture: primary aggregate + calibration
    family=dict(isolated=0.2, stripes=0.4, bursts=0.4),
    bandset=dict(b11=0.2, b12=0.2, same=0.4, displaced=0.2),
    isolated_frac=[0.01, 0.05, 0.10],
    stripe_width=[1, 2, 4, 8],
    burst_width=[1, 2, 4, 8],
    burst_len=(16, 128),
)
STRESS = dict(
    family=dict(isolated=0.2, stripes=0.4, bursts=0.4),
    bandset=dict(b11=0.2, b12=0.2, same=0.4, displaced=0.2),
    isolated_frac=[0.30],
    stripe_width=[16, 32, 64],
    burst_width=[16, 32],
    burst_len=(128, 256),
)

BROAD = dict(  # fairness control (F2): PRIMARY + STRESS widths in one training mixture
    family=dict(isolated=0.2, stripes=0.4, bursts=0.4),
    bandset=dict(b11=0.2, b12=0.2, same=0.4, displaced=0.2),
    isolated_frac=[0.01, 0.05, 0.10, 0.30],
    stripe_width=[1, 2, 4, 8, 16, 32, 64],
    burst_width=[1, 2, 4, 8, 16, 32],
    burst_len=(16, 256),
)
SPECS = dict(primary=PRIMARY, stress=STRESS, broad=BROAD)


def _choice(rng, d):
    k = list(d)
    p = np.array([d[x] for x in k], float)
    return k[rng.choice(len(k), p=p / p.sum())]


def _lines(rng, width, orient, n, length=None):
    m = np.zeros((H, W), bool)
    for _ in range(n):
        pos = rng.integers(0, (H if orient == 0 else W) - width + 1)
        if length is None:
            s, e = 0, W if orient == 0 else H
        else:
            L = int(rng.integers(length[0], length[1] + 1))
            s = int(rng.integers(-L // 2, (W if orient == 0 else H) - L // 2))
            e = s + L
            s = max(s, 0)
        if orient == 0:
            m[pos:pos + width, s:e] = True
        else:
            m[s:e, pos:pos + width] = True
    return m


def base_mask(rng, family, spec, width=None):
    """Return (missing[H,W] bool, info dict) for one band."""
    if family == "isolated":
        f = spec["isolated_frac"][rng.integers(len(spec["isolated_frac"]))]
        return rng.random((H, W)) < f, dict(frac_param=float(f), width=1, orient=-1)
    orient = int(rng.integers(2))
    if family == "stripes":
        w = int(width or spec["stripe_width"][rng.integers(len(spec["stripe_width"]))])
        n = int(rng.integers(1, max(2, 64 // max(w, 8)) + 1))  # cap total fraction ~25-50%
        return _lines(rng, w, orient, n), dict(width=w, orient=orient, n=n)
    if family == "bursts":
        w = int(width or spec["burst_width"][rng.integers(len(spec["burst_width"]))])
        n = int(rng.integers(2, 21 if w <= 8 else 7))
        return _lines(rng, w, orient, n, spec["burst_len"]), dict(width=w, orient=orient, n=n)
    if family == "block2d":
        m = np.zeros((H, W), bool)
        n = int(rng.integers(1, 4))
        for _ in range(n):
            h, w = rng.integers(32, 97, size=2)
            r, c = rng.integers(0, H - h), rng.integers(0, W - w)
            m[r:r + h, c:c + w] = True
        return m, dict(width=-1, orient=-1, n=n)
    if family == "wholeband":
        return np.ones((H, W), bool), dict(width=H, orient=-1)
    raise ValueError(family)


def sample_mask(seed, spec=PRIMARY, family=None, bandset=None, width=None):
    """Return D[2,H,W] (True=retained) and an info dict. Deterministic in `seed`."""
    rng = np.random.default_rng(seed)
    family = family or _choice(rng, spec["family"])
    bandset = bandset or _choice(rng, spec["bandset"])
    miss, info = base_mask(rng, family, spec, width)
    if bandset == "b11":
        m = np.stack([miss, np.zeros_like(miss)])
    elif bandset == "b12":
        m = np.stack([np.zeros_like(miss), miss])
    elif bandset == "same":
        m = np.stack([miss, miss])
    elif bandset == "displaced":
        sh = int(rng.integers(1, 17)) * (1 if rng.random() < 0.5 else -1)
        ax = 0 if info.get("orient", 0) in (0, -1) else 1
        m2 = np.roll(miss, sh, axis=ax)
        m = np.stack([miss, m2])
        info["shift"] = sh
    else:
        raise ValueError(bandset)
    info.update(family=family, bandset=bandset, seed=int(seed))
    return ~m, info


def mask_width_m(info):
    return info["width"] * PIXEL_M if info.get("width", -1) > 0 else -1
