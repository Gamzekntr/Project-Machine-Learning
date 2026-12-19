"""Sanity checks for rotations.py and fokker_planck.py."""
import math
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "MS1")]
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)

from model import Model
from MS2.rotations import random_rotation, random_rotation_matrices, equivariance_error
from MS2.fokker_planck import fokker_planck_residual, dsm_fp_loss


class GaussianModel(torch.nn.Module):
    """Exact energy of N(0, var0 I) data under the VP-SDE, so the true FP residual is 0."""

    def __init__(self, var0=2.5):
        super().__init__()
        self.vp, self.var0 = Model(2), var0

    def beta(self, t):
        return self.vp.beta(t)

    def marginal(self, t):
        return self.vp.marginal(t)

    def var(self, t):
        m, _ = self.marginal(t)
        return m ** 2 * self.var0 + 1 - m ** 2

    def energy(self, X, t):
        t = torch.as_tensor(t, dtype=X.dtype).expand(X.shape[0])
        v = self.var(t)
        return 0.5 * X.flatten(1).pow(2).sum(-1) / v + 0.5 * X[0].numel() * torch.log(2 * math.pi * v)

    def forward(self, X, t, create_graph=True):
        with torch.enable_grad():
            x = X.detach().requires_grad_(True)
            g, = torch.autograd.grad(self.energy(x, t).sum(), x, create_graph=create_graph)
        return -g


def test_rotation_matrices():
    R = random_rotation_matrices(20000, dtype=torch.float64)
    assert (R @ R.transpose(1, 2) - torch.eye(3)).abs().max() < 1e-10
    assert (torch.det(R) - 1).abs().max() < 1e-10
    assert R.mean(0).abs().max() < 0.03


def test_random_rotation():
    X = torch.randn(64, 5, 3)
    X = X - X.mean(1, keepdim=True)
    Y = random_rotation(X)
    assert (torch.cdist(X, X) - torch.cdist(Y, Y)).abs().max() < 1e-10
    assert not torch.allclose(X, Y)
    Yf = random_rotation(X.reshape(64, -1))
    assert Yf.shape == (64, 15)
    assert (Yf.reshape(64, 5, 3).norm(dim=-1) - X.norm(dim=-1)).abs().max() < 1e-10


def test_equivariance_of_invariant_model():
    X = torch.randn(32, 5, 3)
    assert equivariance_error(GaussianModel(), X - X.mean(1, keepdim=True), 0.1) < 1e-8


def test_fp_residual_unbiased():
    model, K, n = GaussianModel(), 2000, 100
    for tv in [0.01, 0.1, 0.5]:
        t = torch.full((n,), tv)
        m, sig = model.marginal(t)
        x = m[:, None] * math.sqrt(model.var0) * torch.randn(n, 2) + sig[:, None] * torch.randn(n, 2)
        R = fokker_planck_residual(model, x.repeat(K, 1), t.repeat(K)).reshape(K, n)
        z = R.mean(0) / (R.std(0) / math.sqrt(K))
        assert z.abs().mean() < 1.5, f"t={tv}: residual biased (mean |z| = {z.abs().mean():.2f})"


def test_fp_loss_backward():
    net = Model(2, 32, 2)
    loss, dsm, fp = dsm_fp_loss(net, torch.randn(128, 2), alpha=5e-4)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None for p in net.parameters())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
