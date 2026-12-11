"""Fokker-Planck regularization (Plainer et al. 2025, Eq. 8-14, App. A.2-A.3).

Works with any energy-based model exposing energy(X, t), forward(X, t) = -grad E,
beta(t) and marginal(t). log p_theta = -E_theta.
"""
import time

import torch
import torch.nn as nn

T_EPS = 1e-3
H_S, H_D = 1e-3, 5e-4
SIGMA_FP = 1e-4


def _dot(a, b):
    return (a * b).flatten(1).sum(-1)


def _bcast(t, X):
    return t.reshape(-1, *([1] * (X.dim() - 1)))


def _energy_and_score(model, X, t):
    with torch.enable_grad():
        x = X if X.requires_grad else X.detach().requires_grad_(True)
        E = model.energy(x, t)
        g, = torch.autograd.grad(E.sum(), x, create_graph=True)
    return E, -g


def dt_log_p(model, X, t, E_center=None, hs=H_S, hd=H_D):
    # Eq. 14, non-uniform 3-point stencil
    n = X.shape[0]
    E = model.energy(torch.cat([X, X]), torch.cat([t + hd, t - hs]))
    E_plus, E_minus = E[:n], E[n:]
    if E_center is None:
        E_center = model.energy(X, t)
    num = hs ** 2 * (-E_plus) + (hd ** 2 - hs ** 2) * (-E_center) - hd ** 2 * (-E_minus)
    return num / (hs * hd * (hs + hd))


def fokker_planck_residual(model, X, t, v=None, sigma=SIGMA_FP, hs=H_S, hd=H_D):
    """Single-sample weak residual R~(x, t; v), Eq. 12 / 30, for the VP-SDE. Shape (N,)."""
    if v is None:
        v = sigma * torch.randn_like(X)
    n, D = X.shape[0], X[0].numel()
    t = torch.as_tensor(t, dtype=X.dtype, device=X.device).expand(n)
    beta = model.beta(t)

    E, s = _energy_and_score(model, torch.cat([X + v, X - v]), torch.cat([t, t]))
    E_p, s_p, s_m = E[:n], s[:n], s[n:]
    xp = X + v

    div = _dot(v / sigma, (s_p - s_m) / (2 * sigma))
    sq = _dot(s_p, s_p)
    f_dot_s = -0.5 * beta * _dot(xp, s_p)
    div_f = -0.5 * beta * D
    return 0.5 * beta * (div + sq) - f_dot_s - div_f - dt_log_p(model, xp, t, E_p, hs, hd)


def fp_loss(model, X, t, sigma=SIGMA_FP, t_max=1.0):
    """lambda(t) D^-2 R~(v) R~(v'), Eq. 13. lambda(t) = sigma_t^2 matches the DSM weighting."""
    mask = t <= t_max
    if not mask.any():
        return X.new_zeros(())
    X, t = X[mask], t[mask]
    n, D = X.shape[0], X[0].numel()
    v = sigma * torch.randn(2 * n, *X.shape[1:], dtype=X.dtype, device=X.device)
    R = fokker_planck_residual(model, torch.cat([X, X]), torch.cat([t, t]), v, sigma)
    _, sig = model.marginal(t)
    return (sig ** 2 * R[:n] * R[n:]).sum() / (D ** 2 * mask.numel())


def dsm_fp_loss(model, x0, alpha=5e-4, fp_t_max=1.0, sigma=SIGMA_FP, augment=None):
    """Eq. 10: DSM + alpha * FP on the same (x_t, t). Returns (total, dsm, fp)."""
    if augment is not None:
        x0 = augment(x0)
    n = x0.shape[0]
    t = T_EPS + (1 - T_EPS) * torch.rand(n, dtype=x0.dtype, device=x0.device)
    m, sig = model.marginal(t)
    eps = torch.randn_like(x0)
    xt = _bcast(m, x0) * x0 + _bcast(sig, x0) * eps
    dsm = ((_bcast(sig, x0) * model(xt, t) + eps) ** 2).flatten(1).sum(-1).mean()
    if alpha == 0:
        return dsm, dsm.detach(), x0.new_zeros(())
    fp = fp_loss(model, xt, t, sigma, fp_t_max)
    return dsm + alpha * fp, dsm.detach(), fp.detach()


def train_fp(model, data, epochs=180, batch_size=128, lr_max=1e-3, lr_min=1e-5,
             alpha=5e-4, fp_t_max=1.0, augment=None, clip=10.0, log_every=10):
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max)
    n = data.shape[0]
    spe = max(1, n // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * spe, eta_min=lr_min)
    hist = {"total": [], "dsm": [], "fp": []}
    t0 = time.time()
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, device=data.device)
        run = torch.zeros(3)
        for i in range(spe):
            loss, dsm, fp = dsm_fp_loss(model, data[perm[i * batch_size:(i + 1) * batch_size]],
                                        alpha, fp_t_max, augment=augment)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step(); sched.step()
            run += torch.tensor([loss.item(), dsm.item(), fp.item()])
        for k, val in zip(hist, run / spe):
            hist[k].append(val.item())
        if ep % log_every == 0 or ep == epochs - 1:
            print(f"epoch {ep + 1:4d}/{epochs}  dsm {hist['dsm'][-1]:.4f}  "
                  f"fp {hist['fp'][-1]:.3e}  ({time.time() - t0:.0f}s)", flush=True)
    return hist


def fp_error_curve(model, x0, ts, n=1000, n_v=8):
    """RMS of the weak residual vs t (cf. Fig. 6/11), averaged over n_v perturbations."""
    out = []
    x0 = x0[:n]
    for tv in ts:
        t = torch.full((x0.shape[0],), float(tv), dtype=x0.dtype, device=x0.device)
        m, sig = model.marginal(t)
        xt = _bcast(m, x0) * x0 + _bcast(sig, x0) * torch.randn_like(x0)
        R = torch.stack([fokker_planck_residual(model, xt, t).detach() for _ in range(n_v)]).mean(0)
        out.append(R.pow(2).mean().sqrt().item())
    return out
