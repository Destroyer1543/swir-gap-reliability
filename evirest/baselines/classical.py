"""Classical point-reconstruction baselines. All outputs are projected (available values copied).

- linear_interp : 1-D linear interpolation across the gap along rows and columns; the axis
                  with the shorter bracketing gap is used; one-sided edges -> nearest value.
- harmonic      : Laplace inpainting (Dirichlet data = available values), Jacobi iterations
                  on GPU initialised from linear_interp.
- fasthyin      : FastHyIn (Zhuang & Bioucas-Dias 2018, Alg. 3 simplified for diagonal noise):
                  HySime noise estimate -> whitening -> subspace from complete pixels ->
                  per-pixel least-squares coefficients for incomplete pixels -> BM3D on
                  eigen-images -> back-projection.
"""
import numpy as np
import torch
import torch.nn.functional as F


def _fill_idx(avail, reverse=False):
    """For each position along the last axis, index of nearest available sample on one side (-1 none)."""
    L = avail.shape[-1]
    idx = np.where(avail, np.arange(L), -1 if not reverse else L)
    if not reverse:
        return np.maximum.accumulate(idx, axis=-1)
    out = np.minimum.accumulate(idx[..., ::-1], axis=-1)[..., ::-1]
    return np.where(out == L, -1, out)


def _interp_axis(val, avail):
    """Interpolate along last axis. Returns (estimate, gap_length) with gap_length=inf if no data."""
    L = val.shape[-1]
    lft = _fill_idx(avail)
    rgt = _fill_idx(avail, reverse=True)
    pos = np.arange(L)
    has_l, has_r = lft >= 0, rgt >= 0
    vl = np.take_along_axis(val, np.clip(lft, 0, L - 1), -1)
    vr = np.take_along_axis(val, np.clip(rgt, 0, L - 1), -1)
    w = np.where(has_l & has_r, (pos - lft) / np.maximum(rgt - lft, 1), 0.0)
    est = np.where(has_l & has_r, (1 - w) * vl + w * vr, np.where(has_l, vl, vr))
    gap = np.where(has_l & has_r, rgt - lft, np.where(has_l | has_r, 2 * L, np.inf)).astype(np.float64)
    return est, gap


def linear_interp(x, avail):
    """x [..., H, W], avail bool same shape -> projected estimate."""
    er, gr = _interp_axis(x, avail)
    ec, gc = _interp_axis(np.swapaxes(x, -1, -2), np.swapaxes(avail, -1, -2))
    ec, gc = np.swapaxes(ec, -1, -2), np.swapaxes(gc, -1, -2)
    est = np.where(gr <= gc, er, ec)
    none = np.isinf(gr) & np.isinf(gc)
    if none.any():  # band fully missing: fall back to 0 placeholder
        est = np.where(none, 0.0, est)
    return np.where(avail, x, est)


@torch.no_grad()
def harmonic(x, avail, iters=2000, init=None):
    """x, avail: [B,C,H,W] tensors (GPU). Jacobi iterations of the discrete Laplace equation."""
    u = init.clone() if init is not None else torch.where(avail, x, torch.zeros_like(x))
    k = torch.tensor([[0, 0.25, 0], [0.25, 0, 0.25], [0, 0.25, 0]], device=x.device, dtype=x.dtype)
    k = k.view(1, 1, 3, 3).repeat(x.shape[1], 1, 1, 1)
    for _ in range(iters):
        un = F.conv2d(F.pad(u, (1, 1, 1, 1), mode="replicate"), k, groups=x.shape[1])
        u = torch.where(avail, x, un)
    return u


def hysime_noise(Y):
    """HySime noise estimation by multiple regression. Y [nb, n] -> noise matrix [nb, n]."""
    nb = Y.shape[0]
    R = Y @ Y.T
    Rinv = np.linalg.inv(R + 1e-6 * np.eye(nb) * np.trace(R) / nb)
    W = np.zeros_like(Y)
    for i in range(nb):
        Xi = Rinv - np.outer(Rinv[:, i], Rinv[i, :]) / Rinv[i, i]
        Ri = R[:, i]
        beta = Xi @ Ri
        beta[i] = 0
        W[i] = Y[i] - beta @ Y
    return W


def hysime_subspace(Y, Wn):
    """HySime signal subspace dimension. Returns k (>=1)."""
    n = Y.shape[1]
    X = Y - Wn
    Rn = Wn @ Wn.T / n
    Rx = X @ X.T / n
    e, E = np.linalg.eigh(Rx)
    E = E[:, ::-1]
    Py = np.einsum("ij,jk,ki->i", E.T, Y @ Y.T / n, E)
    Pn = np.einsum("ij,jk,ki->i", E.T, Rn, E)
    cost = -Py + 2 * Pn  # HySime per-direction cost
    k = int(np.sum(cost < 0))
    return max(k, 1)


def fasthyin(x, avail, k=None, kmin=3):
    """x [nb,H,W] float, avail [nb,H,W] bool -> projected estimate (numpy). CPU (BM3D)."""
    import bm3d
    nb, H, W = x.shape
    Y = x.reshape(nb, -1).astype(np.float64)
    A = avail.reshape(nb, -1)
    comp = A.all(0)
    Yc = Y[:, comp]
    Wn = hysime_noise(Yc)
    sig = np.sqrt(np.maximum((Wn ** 2).mean(1), 1e-10))  # diagonal noise std per band
    Yw = Y / sig[:, None]
    Ycw = Yc / sig[:, None]
    if k is None:
        k = max(hysime_subspace(Ycw, Wn / sig[:, None]), kmin)
    k = min(k, nb - 2)
    U, S, _ = np.linalg.svd(Ycw @ Ycw.T / Ycw.shape[1])
    E = U[:, :k]
    Z = E.T @ np.where(A, Yw, 0.0)
    inc = np.where(~comp)[0]
    if len(inc):
        pats, inv = np.unique(A[:, inc].T, axis=0, return_inverse=True)
        for pi, pat in enumerate(pats):
            cols = inc[inv.ravel() == pi]
            Eo = E[pat]
            if pat.sum() < k:
                Z[:, cols] = np.linalg.lstsq(Eo, Yw[pat][:, cols], rcond=None)[0]
            else:
                Z[:, cols] = np.linalg.solve(Eo.T @ Eo, Eo.T @ Yw[pat][:, cols])
    Zi = Z.reshape(k, H, W)
    prof = bm3d.BM3DProfile()
    prof.num_threads = 1  # deterministic, and no CPU oversubscription under process parallelism
    Zd = np.stack([bm3d.bm3d(Zi[j], sigma_psd=1.0, profile=prof) for j in range(k)])
    Xw = E @ Zd.reshape(k, -1)
    est = (Xw * sig[:, None]).reshape(nb, H, W)
    return np.where(avail, x, est), k


@torch.no_grad()
def wclf(x, avail, k=8, iters=10, ridge=1e-4, win=128, seed=0):
    """Within-class local fitting (Shen et al. 2011, MODIS band-6 style; adapted from the sibling
    /root/EviRest implementation with a fixed RNG and Boolean projection).

    x, avail: [NB,H,W] tensors (one chip). In each win x win tile: k-means (cosine) on fully
    observed spectra; every incomplete pixel is assigned a class from its observed bands; missing
    bands are regressed (ridge, with intercept) on the observed bands within that class.
    Pixels with no observed band fall back to 0 placeholder (never targets in the SWIR task)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    B, H, W = x.shape
    dev = x.device
    out = torch.where(avail, x, torch.zeros_like(x))
    full = avail.all(0)
    for i0 in range(0, H, win):
        for j0 in range(0, W, win):
            ys = x[:, i0:i0 + win, j0:j0 + win]
            Ms = avail[:, i0:i0 + win, j0:j0 + win]
            fs = full[i0:i0 + win, j0:j0 + win]
            X = ys.reshape(B, -1).T
            Mm = Ms.reshape(B, -1).T
            F_ = X[fs.reshape(-1)]
            if F_.shape[0] < 4 * k:
                F_ = x.reshape(B, -1).T[full.reshape(-1)]
            if F_.shape[0] < 10:
                continue
            Z = F_ / F_.norm(dim=1, keepdim=True).clamp(min=1e-6)
            C = Z[torch.randperm(Z.shape[0], generator=g)[:k].to(dev)].clone()
            for _ in range(iters):
                lab = torch.cdist(Z, C).argmin(1)
                for c in range(C.shape[0]):
                    sel = lab == c
                    if sel.any():
                        C[c] = Z[sel].mean(0)
            lab = torch.cdist(Z, C).argmin(1)
            Mf = Mm.float()
            Xu = (X * Mf) / (X * Mf).norm(dim=1, keepdim=True).clamp(min=1e-6)
            Cn = C[None] * Mf[:, None]
            Cu = Cn / Cn.norm(dim=2, keepdim=True).clamp(min=1e-6)
            plab = (Xu[:, None] * Cu).sum(-1).argmax(1)
            miss_pix = (~Mm).any(1) & Mm.any(1)
            est = torch.zeros_like(X)
            for c in range(C.shape[0]):
                Fc = F_[lab == c]
                if Fc.shape[0] < B + 2:
                    Fc = F_
                tgt = miss_pix & (plab == c)
                if not tgt.any():
                    continue
                Xt, Mt = X[tgt], Mm[tgt]
                pats, inv = torch.unique(Mt, dim=0, return_inverse=True)
                rows_all = torch.nonzero(tgt).squeeze(1)
                for pi in range(pats.shape[0]):
                    obs = pats[pi]
                    A = torch.cat([Fc[:, obs], torch.ones(Fc.shape[0], 1, device=dev)], 1)
                    G = A.T @ A + ridge * torch.eye(A.shape[1], device=dev)
                    coef = torch.linalg.solve(G, A.T @ Fc)
                    sel = inv == pi
                    Ap = torch.cat([Xt[sel][:, obs], torch.ones(int(sel.sum()), 1, device=dev)], 1)
                    est[rows_all[sel]] = Ap @ coef
            blk = est.T.reshape(B, ys.shape[1], ys.shape[2])
            use = miss_pix.reshape(ys.shape[1], ys.shape[2])[None] & ~Ms
            out[:, i0:i0 + win, j0:j0 + win] = torch.where(use, blk, out[:, i0:i0 + win, j0:j0 + win])
    return torch.where(avail, x, out)


@torch.no_grad()
def halrtc(x, avail, rho=1e-2, iters=100, alphas=(1 / 3, 1 / 3, 1 / 3), patch=128):
    """HaLRTC low-rank tensor completion (Liu, Musialski, Wonka, Ye; IEEE TPAMI 2013) on non-overlapping
    spatial patches of the (H, W, B) tensor; ADMM with singular-value thresholding of the three unfoldings
    (equal weights), rho grown by 1.1 per iteration (as in the sibling implementation). Boolean projection."""
    B, H, W = x.shape
    out = torch.where(avail, x, torch.zeros_like(x))
    for i0 in range(0, H, patch):
        for j0 in range(0, W, patch):
            T = x[:, i0:i0 + patch, j0:j0 + patch].permute(1, 2, 0).contiguous()
            Om = avail[:, i0:i0 + patch, j0:j0 + patch].permute(1, 2, 0)
            if Om.all() or not Om.any():
                continue
            X = torch.where(Om, T, T[Om].mean())
            Ys = [torch.zeros_like(X) for _ in range(3)]
            dims = X.shape
            r = rho
            for _ in range(iters):
                Ms_ = []
                for n in range(3):
                    Xn = torch.movedim(X + Ys[n] / r, n, 0).reshape(dims[n], -1)
                    U, S, Vh = torch.linalg.svd(Xn, full_matrices=False)
                    S = (S - alphas[n] / r).clamp(min=0)
                    Ms_.append(torch.movedim(((U * S) @ Vh).reshape([dims[n]] + [dims[k] for k in range(3) if k != n]), 0, n))
                X = sum(Ms_[n] - Ys[n] / r for n in range(3)) / 3
                X = torch.where(Om, T, X)
                for n in range(3):
                    Ys[n] = Ys[n] - r * (Ms_[n] - X)
                r *= 1.1
            out[:, i0:i0 + patch, j0:j0 + patch] = X.permute(2, 0, 1)
    return torch.where(avail, x, out)
