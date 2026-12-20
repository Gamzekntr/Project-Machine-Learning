"""Train the graph transformer on Alanine Dipeptide and generate new samples.

python MS2/train_aldp.py --out aldp_rot.pt                  # with random rotations
python MS2/train_aldp.py --no-rotation --out aldp_norot.pt  # without (for the equivariance comparison)

Saves the trained model, the loss curve and generated samples (in nm) in one .pt file.
"""
import argparse
import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "MS1")]

from data import get_split
from fokker_planck import train_fp, T_EPS
from graph_transformer import GraphTransformer
from rotations import random_rotation


def prepare_data(n_samples, seed):
    """Training molecules, centered and scaled so the data has roughly unit variance.

    The VP diffusion assumes unit-variance data, but the positions are in nm and much
    smaller. We divide by one number `scale` (the same for all atoms and directions,
    so rotations still work) and keep it to convert samples back to nm.
    Returns (normalized data of shape (N, 22, 3), scale).
    """
    x = torch.as_tensor(get_split("aldp", "train", n_samples=n_samples, seed=seed), dtype=torch.float32)
    x = x - x.mean(dim=1, keepdim=True)        # center every molecule
    scale = float(x.std())
    return x / scale, scale


@torch.no_grad()
def sample_molecules(model, n, n_steps=500, batch_size=1000, seed=0):
    """Generate n molecules with the reverse VP-SDE (same steps as model.sample_iid,
    but for shape (n, n_atoms, 3)). Returns normalized, centered samples."""
    g = torch.Generator().manual_seed(seed)
    model.eval()
    times = torch.linspace(1.0, T_EPS, n_steps + 1)
    out = []
    for start in range(0, n, batch_size):
        m = min(batch_size, n - start)
        x = torch.randn(m, model.n_atoms, 3, generator=g)     # start from pure noise
        for k in range(n_steps):
            t, h = times[k], times[k] - times[k + 1]
            b = model.beta(t)
            s = model(x, t, create_graph=False)
            x = x + (0.5 * b * x + b * s) * h                  # deterministic part
            if k < n_steps - 1:                                # random part (not in the last step)
                x = x + torch.sqrt(b * h) * torch.randn(x.shape, generator=g)
        out.append(x - x.mean(dim=1, keepdim=True))
        print(f"  sampled {start + m}/{n}", flush=True)
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-rotation", action="store_true", help="train without random rotations")
    p.add_argument("--n-train", type=int, default=50_000)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--n-gen", type=int, default=3_000, help="number of molecules to generate")
    p.add_argument("--sample-steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="aldp_rot.pt")
    a = p.parse_args()
    torch.manual_seed(a.seed)

    data, scale = prepare_data(a.n_train, a.seed)
    n_atoms = data.shape[1]
    print(f"training data: {tuple(data.shape)}, scale = {scale:.4f} nm")

    # Every atom gets its own type (0, 1, ..., 21). With element types only (C, H, N, O)
    # the model could not tell e.g. the different hydrogens apart, and it would give the
    # same energy to a molecule where two of them are swapped (with broken bonds).
    atom_types = torch.arange(n_atoms)
    model = GraphTransformer(n_atoms, a.hidden, a.heads, a.layers, atom_types)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params}, random rotations: {not a.no_rotation}")

    augment = None if a.no_rotation else random_rotation
    t0 = time.time()
    hist = train_fp(model, data, epochs=a.epochs, batch_size=a.batch, alpha=0.0, augment=augment)
    train_seconds = time.time() - t0

    print(f"generating {a.n_gen} molecules")
    samples_nm = sample_molecules(model, a.n_gen, a.sample_steps, seed=a.seed) * scale

    torch.save({"model": model.state_dict(), "scale": scale, "args": vars(a),
                "n_params": n_params, "train_seconds": train_seconds,
                "loss": hist["dsm"], "samples_nm": samples_nm}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
