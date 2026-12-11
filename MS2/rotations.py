import torch


def random_rotation_matrices(n, generator=None, dtype=torch.float32, device="cpu"):
    """n Haar-uniform matrices in SO(3) via QR of a Gaussian matrix."""
    A = torch.randn(n, 3, 3, generator=generator, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diagonal(R, dim1=-2, dim2=-1)).unsqueeze(-2)
    Q[:, :, 0] *= torch.det(Q).unsqueeze(-1)
    return Q.to(dtype=dtype, device=device)


def random_rotation(X, generator=None, return_matrices=False):
    """Independent random rotation per sample. X: (N, n_atoms, 3) or flattened (N, 3*n_atoms), centred."""
    flat = X.dim() == 2
    x = X.reshape(X.shape[0], -1, 3) if flat else X
    R = random_rotation_matrices(x.shape[0], generator, x.dtype, x.device)
    out = torch.einsum("nij,naj->nai", R, x)
    out = out.reshape(X.shape) if flat else out
    return (out, R) if return_matrices else out


@torch.no_grad()
def equivariance_error(model, X, t, n_rot=8):
    """Mean relative error || s(Rx, t) - R s(x, t) || / || s(x, t) || over random rotations."""
    shape = X.shape
    s = model(X, t, create_graph=False).reshape(shape[0], -1, 3)
    errs = []
    for _ in range(n_rot):
        XR, R = random_rotation(X, return_matrices=True)
        sR = model(XR, t, create_graph=False).reshape(shape[0], -1, 3)
        Rs = torch.einsum("nij,naj->nai", R, s)
        errs.append(((sR - Rs).flatten(1).norm(dim=-1) / s.flatten(1).norm(dim=-1)).mean())
    return torch.stack(errs).mean().item()
