"""Observed-only local spectral evidence: subspace fit, conditioning, and disjoint audit.

For each 32x32 cell of the central 128x128 scoring region, the context window is the cell
plus a 64-pixel margin (160x160). Reference spectra are context pixels whose nine bands
are ALL available in the masked input; hidden values can never enter (they are by
definition unavailable). Reference spectra are split deterministically into fit/audit
sets by an 8x8-pixel block checkerboard in chip coordinates.

All computations are in working units z = (x - mean_b) / std_b (training-global constants)
and are wrapped in no_grad (stop-gradient).

Patterns (missing SWIR set F at a target pixel): 0 -> {B11}, 1 -> {B12}, 2 -> {B11,B12}.
"""
import math
import torch

from ..config import SWIR
PATTERNS = [[SWIR[0]], [SWIR[1]], list(SWIR)]
CELL, MARGIN, REGION0, REGION = 32, 64, 64, 128
WIN = CELL + 2 * MARGIN  # 160
NCELL = REGION // CELL  # 4


def _windows(t, stride):
    """t [B,C,256,256] -> [B*16, C, P] context windows, subsampled by `stride`."""
    B, C = t.shape[:2]
    w = t.unfold(2, WIN, CELL).unfold(3, WIN, CELL)  # [B,C,4,4,160,160]
    w = w[..., ::stride, ::stride]
    w = w.permute(0, 2, 3, 1, 4, 5).reshape(B * NCELL * NCELL, C, -1)
    return w


def _cells(t):
    """t [B,C,128,128] (region) -> [B*16, C, 32*32]."""
    B, C = t.shape[:2]
    w = t.reshape(B, C, NCELL, CELL, NCELL, CELL).permute(0, 2, 4, 1, 3, 5)
    return w.reshape(B * NCELL * NCELL, C, CELL * CELL)


def _uncells(t, B):
    """[B*16, C, 1024] -> [B, C, 128, 128]."""
    C = t.shape[1]
    t = t.reshape(B, NCELL, NCELL, C, CELL, CELL).permute(0, 3, 1, 4, 2, 5)
    return t.reshape(B, C, REGION, REGION)


def _wquantile(v, w, qs):
    """Quantiles of v [N,P] over entries with w>0 (rows with no entries -> 0)."""
    vv = torch.where(w > 0, v, torch.full_like(v, float("nan")))
    out = torch.nanquantile(vv, torch.tensor(qs, device=v.device, dtype=v.dtype), dim=1)  # [Q,N]
    return torch.nan_to_num(out, nan=0.0)


@torch.no_grad()
def local_evidence(x, M, mean, std, prop=None, rank=3, stride=2, n_knn=5, n_knn_ref=512,
                   lam_floor=1e-4, r_floor=1e-4, r_shrink=0.2, min_audit=20, ridge=1e-2, absent=(),
                   global_model=None):
    """
    x [B,9,256,256] physical reflectance; M [B,9,256,256] bool availability;
    prop [B,2,256,256] neural SWIR proposal (for disagreement), optional.
    Returns dict with region-level tensors [B,*,128,128]:
      feats   - evidence diagnostics per target band (see FEATURE_NAMES)
      local   - local Gaussian-conditional SWIR estimate (pattern at each pixel)
      ridge   - local ridge-regression SWIR estimate
      pattern - pattern index per pixel (-1 where no SWIR hidden)
    global_model: dict(Z [P,9] working-unit spectra, fit [P] bool) -> 'global statistics' ablation
    """
    B = x.shape[0]
    dev = x.device
    z = ((x - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)).float()
    z = torch.where(M, z, torch.zeros_like(z))
    present = [b for b in range(x.shape[1]) if b not in absent]  # absent: bands unavailable everywhere
    full = M[:, present].all(1, keepdim=True).float()  # [B,1,H,W]
    H = W = x.shape[-1]
    rr = torch.arange(H, device=dev).view(-1, 1)
    cc = torch.arange(W, device=dev).view(1, -1)
    fitpat = ((((rr // 8) + (cc // 8)) % 2) == 0).float().view(1, 1, H, W).expand(B, 1, H, W)
    Zw = _windows(z, stride).transpose(1, 2)  # [N,P,9]
    Fw = _windows(full, stride)[:, 0]  # [N,P]
    Pw = _windows(fitpat, stride)[:, 0]
    wf = Fw * Pw
    wa = Fw * (1 - Pw)
    if global_model is not None:
        # ablation: context set replaced by a fixed sample of training-global spectra
        Zg, gfit = global_model["Z"].float(), global_model["fit"].float()
        Nn = Zw.shape[0]
        Zw = Zg[None].expand(Nn, -1, -1)
        wf = gfit[None].expand(Nn, -1)
        wa = (1 - gfit)[None].expand(Nn, -1)
    n_fit = wf.sum(1)
    n_aud = wa.sum(1)
    N = Zw.shape[0]
    nb = x.shape[1]
    eps = 1e-8
    # ---- local PCA on fit spectra
    mu = (wf[..., None] * Zw).sum(1) / (n_fit[:, None] + eps)
    Zc = (Zw - mu[:, None]) * wf[..., None].sqrt()
    S = Zc.transpose(1, 2) @ Zc / (n_fit[:, None, None] + eps)
    S = S + 1e-6 * torch.eye(nb, device=dev)
    evals, evecs = torch.linalg.eigh(S)
    U = evecs[:, :, -rank:].flip(-1)  # [N,9,r]
    Lam = evals[:, -rank:].flip(-1).clamp_min(lam_floor)  # [N,r]
    resid = (Zw - mu[:, None]) - (Zw - mu[:, None]) @ U @ U.transpose(1, 2)
    rvar = (wf[..., None] * resid ** 2).sum(1) / (n_fit[:, None] + eps)  # [N,9]
    R = ((1 - r_shrink) * rvar + r_shrink * rvar.mean(1, keepdim=True)).clamp_min(r_floor)
    min_fit = max(5 * len(present), 20 * rank)
    fail = (n_fit < min_fit) | (n_aud < min_audit)  # [N]
    tot_var = S.diagonal(dim1=1, dim2=2).sum(1)
    expl = Lam.sum(1) / (tot_var + eps)

    # ---- target pixels (region cells)
    zr = z[:, :, REGION0:REGION0 + REGION, REGION0:REGION0 + REGION]
    Mr = M[:, :, REGION0:REGION0 + REGION, REGION0:REGION0 + REGION]
    Zt = _cells(zr).transpose(1, 2)  # [N,1024,9]
    h11 = ~Mr[:, SWIR[0]]
    h12 = ~Mr[:, SWIR[1]]
    pattern = torch.full_like(h11, -1, dtype=torch.long)
    pattern[h11 & ~h12] = 0
    pattern[~h11 & h12] = 1
    pattern[h11 & h12] = 2
    pat_c = _cells(pattern[:, None].float())[:, 0].long()  # [N,1024]
    avail_c = _cells(Mr.float()).transpose(1, 2) > 0.5  # [N,1024,nb] per-pixel band availability
    if prop is not None:
        pz = ((prop - mean[SWIR].view(1, 2, 1, 1)) / std[SWIR].view(1, 2, 1, 1)).float()
        pz = _cells(pz[:, :, REGION0:REGION0 + REGION, REGION0:REGION0 + REGION]).transpose(1, 2)  # [N,1024,2]

    # knn reference subset of audit spectra (deterministic: first n_knn_ref by order)
    order = torch.argsort(-wa, dim=1, stable=True)[:, :n_knn_ref]
    Zk = torch.gather(Zw, 1, order[..., None].expand(-1, -1, nb))
    wk = torch.gather(wa, 1, order)

    nf = len(FEATURE_NAMES)
    feats = torch.zeros(N, 2, nf, CELL * CELL, device=dev)
    local = torch.zeros(N, 2, CELL * CELL, device=dev)
    ridge_pred = torch.zeros(N, 2, CELL * CELL, device=dev)
    eyeR = torch.eye(rank, device=dev)
    pfail = torch.zeros(N, CELL * CELL, device=dev)  # per-pixel failure (pattern without observed bands)
    for k, Fset in enumerate(PATTERNS):
        sel_all = pat_c == k  # [N,1024]
        cidx = sel_all.any(1).nonzero(as_tuple=True)[0]  # only cells containing this pattern
        if len(cidx) == 0:
            continue
        sel = sel_all[cidx]
        mu_, U_, Lam_, R_ = mu[cidx], U[cidx], Lam[cidx], R[cidx]
        Zw_, wf_, wa_, Zt_, Zk_, wk_ = Zw[cidx], wf[cidx], wa[cidx], Zt[cidx], Zk[cidx], wk[cidx]
        n_aud_, n_fit_, expl_ = n_aud[cidx], n_fit[cidx], expl[cidx]
        O = [b for b in range(nb) if b not in Fset and b not in absent]
        if not O:  # nothing observed to condition on (e.g. all guidance removed): explicit support failure
            pfail[cidx] = torch.maximum(pfail[cidx], sel.float())
            continue
        # a conditioning band unavailable at the target pixel itself (e.g. all-band gaps): never condition on its
        # zero placeholder; the pixel is an explicit support failure instead
        miss = sel & ~avail_c[cidx][:, :, O].all(-1)
        if miss.any():
            pfail[cidx] = torch.maximum(pfail[cidx], miss.float())
            sel = sel & ~miss
        Fi = torch.tensor(Fset, device=dev)
        Oi = torch.tensor(O, device=dev)
        UO, UF = U_[:, Oi], U_[:, Fi]  # [n,|O|,r], [n,|F|,r]
        RO = R_[:, Oi]
        G = UO.transpose(1, 2) @ (UO / RO[..., None])  # [n,r,r]
        Cinv = torch.diag_embed(1.0 / Lam_) + G
        L = torch.linalg.cholesky(Cinv + 1e-8 * eyeR)
        C = torch.cholesky_inverse(L)
        K = UF @ C @ (UO / RO[..., None]).transpose(1, 2)  # [n,|F|,|O|]
        var_F = (UF @ C * UF).sum(-1)  # [n,|F|] model ambiguity U_b C U_b^T
        sv = torch.linalg.svdvals(UO / RO.sqrt()[..., None])  # [n,r] unregularized system
        # audit: predict F from O at audit spectra
        pa = mu_[:, Fi][:, None] + (Zw_[:, :, Oi] - mu_[:, Oi][:, None]) @ K.transpose(1, 2)  # [n,P,|F|]
        ea = pa - Zw_[:, :, Fi]
        # local ridge (fit+audit spectra, centered), O -> F
        wr = wf_ + wa_
        nr = wr.sum(1)
        mr = (wr[..., None] * Zw_).sum(1) / (nr[:, None] + eps)
        A = (Zw_[:, :, Oi] - mr[:, Oi][:, None]) * wr[..., None].sqrt()
        Bm = (Zw_[:, :, Fi] - mr[:, Fi][:, None]) * wr[..., None].sqrt()
        AtA = A.transpose(1, 2) @ A / (nr[:, None, None] + eps) + ridge * torch.eye(len(O), device=dev)
        beta = torch.linalg.solve(AtA, A.transpose(1, 2) @ Bm / (nr[:, None, None] + eps))  # [n,|O|,|F|]
        # targets
        yO = Zt_[:, :, Oi]  # [n,1024,|O|]
        dO = yO - mu_[:, Oi][:, None]
        abar = dO @ (UO / RO[..., None]) @ C  # [n,1024,r]
        xF = mu_[:, Fi][:, None] + abar @ UF.transpose(1, 2)  # [n,1024,|F|]
        res = dO - abar @ UO.transpose(1, 2)
        renergy = ((res ** 2) / RO[:, None]).mean(-1)  # [n,1024]
        xR = mr[:, Fi][:, None] + (yO - mr[:, Oi][:, None]) @ beta
        # support distance: kNN in observed bands to audit reference subset
        dist = torch.cdist(yO, Zk_[:, :, Oi])  # [n,1024,K]
        dist = torch.where(wk_[:, None] > 0, dist, torch.full_like(dist, 1e4))
        kk = min(n_knn, dist.shape[-1])
        dk = dist.topk(kk, largest=False).values[..., -1]  # [n,1024]
        dref = torch.cdist(Zk_[:, :, Oi], Zk_[:, :, Oi])
        dref = torch.where((wk_[:, None] > 0) & (wk_[:, :, None] > 0), dref, torch.full_like(dref, 1e4))
        dref = dref + 1e4 * torch.eye(dref.shape[-1], device=dev)
        dk_ref = dref.topk(kk, largest=False).values[..., -1]
        dk_ref = _wquantile(dk_ref, wk_, [0.5])[0]  # [n]
        sdist = torch.log((dk + 1e-3) / (dk_ref[:, None] + 1e-3))
        m = sel.float()[:, None]  # [n,1,1024]
        for j, b in enumerate(Fset):
            bi = SWIR.index(b)
            ae = ea[..., j].abs()
            q = _wquantile(ae, wa_, [0.5, 0.9])  # [2,n]
            bias = (wa_ * ea[..., j]).sum(1) / (n_aud_ + eps)
            f = torch.stack([
                torch.log(var_F[:, j] + 1e-6),
                torch.log(R_[:, b]),
                torch.log(sv[:, -1] + 1e-6),
                torch.log(sv[:, 0] + 1e-6),
                torch.log(q[0] + 1e-4),
                torch.log(q[1] + 1e-4),
                bias,
                torch.log1p(n_fit_) / 8,
                torch.log1p(n_aud_) / 8,
                expl_,
            ], 1)  # [n, nc]
            nc = f.shape[1]
            upd = torch.zeros(len(cidx), nf, CELL * CELL, device=dev)
            upd[:, :nc] = f[..., None] * m
            upd[:, nc] = torch.log(renergy + 1e-4) * m[:, 0]
            upd[:, nc + 1] = sdist * m[:, 0]
            if prop is not None:
                upd[:, nc + 2] = (xF[..., j] - pz[cidx][..., bi]).abs().clamp_max(10).log1p() * m[:, 0]
            feats[cidx, bi] += upd
            local[cidx, bi] += xF[..., j] * m[:, 0]
            ridge_pred[cidx, bi] += xR[..., j] * m[:, 0]
    # support failure: diagnostics replaced by finite sentinel 0, flag channel set
    failf = fail.float()[:, None, None, None]
    feats = feats * (1 - failf)
    feats[:, :, -1] = torch.maximum(fail.float()[:, None, None].expand(-1, 2, CELL * CELL), pfail[:, None])
    feats = _uncells(feats.reshape(N, 2 * nf, -1), B).reshape(B, 2, nf, REGION, REGION)
    local = _uncells(local, B) * std[SWIR].view(1, 2, 1, 1) + mean[SWIR].view(1, 2, 1, 1)
    ridge_pred = _uncells(ridge_pred, B) * std[SWIR].view(1, 2, 1, 1) + mean[SWIR].view(1, 2, 1, 1)
    # fail: per band and pixel, identical to the feature 'fail' channel (cell-level OR per-pixel support failure)
    return dict(feats=feats, local=local, ridge=ridge_pred, pattern=pattern, fail=feats[:, :, -1])


FEATURE_NAMES = ["log_var_model", "log_R", "log_sv_min", "log_sv_max", "log_audit_med", "log_audit_q90",
                 "audit_bias", "log_nfit", "log_naud", "expl_var", "log_resid_energy", "support_dist",
                 "disagree", "fail"]
CONDITIONING = ["log_var_model", "log_R", "log_sv_min", "log_sv_max", "log_nfit", "expl_var", "log_resid_energy"]
AUDIT = ["log_audit_med", "log_audit_q90", "audit_bias", "log_naud", "support_dist"]
