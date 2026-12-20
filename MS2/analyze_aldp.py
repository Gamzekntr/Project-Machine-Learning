"""Results of the Alanine Dipeptide models from train_aldp.py, for the report.

python MS2/analyze_aldp.py --models aldp_rot.pt aldp_norot.pt --names "with rotations" "without rotations"

1. Training curves                         -> aldp_loss.png
2. Ramachandran plot of samples vs data    -> aldp_ramachandran.png  (+ JS / PMF error table)
3. Equivariance error ||s(Rx) - R s(x)|| / ||s(x)|| at several diffusion times
"""
import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "MS1")]

import viz
from data import get_split
from dihedrals import compute_dihedrals
from graph_transformer import GraphTransformer
from metrics import js_distance, pmf_error
from rotations import equivariance_error

EQUIVARIANCE_TIMES = [1e-3, 1e-2, 0.1, 0.5, 1.0]


def load_checkpoint(path):
    """Rebuild the model from a train_aldp.py file. Returns (model, checkpoint dict)."""
    ck = torch.load(path, map_location="cpu")
    a = ck["args"]
    n_atoms = ck["samples_nm"].shape[1]
    model = GraphTransformer(n_atoms, a["hidden"], a["heads"], a["layers"], torch.arange(n_atoms))
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--names", nargs="+", default=None)
    p.add_argument("--n-ref", type=int, default=50_000, help="test molecules for the reference plot")
    p.add_argument("--n-eq", type=int, default=256, help="test molecules for the equivariance error")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    names = a.names or [pathlib.Path(m).stem for m in a.models]
    torch.manual_seed(a.seed)

    models = {name: load_checkpoint(path) for name, path in zip(names, a.models)}
    # Test split: molecules the models have not seen during training.
    test = torch.as_tensor(get_split("aldp", "test", n_samples=a.n_ref, seed=a.seed), dtype=torch.float32)
    test = test - test.mean(dim=1, keepdim=True)

    # 1) Training curves
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for name, (_, ck) in models.items():
        ax.plot(range(1, len(ck["loss"]) + 1), ck["loss"], label=name)
    ax.set_xlabel("epoch"); ax.set_ylabel("DSM loss"); ax.set_yscale("log"); ax.legend()
    fig.savefig("aldp_loss.png")
    print("saved aldp_loss.png")

    # 2) Ramachandran plots: phi/psi of the generated molecules vs the data
    angles = {"Data (test)": compute_dihedrals(test)}
    for name, (_, ck) in models.items():
        angles[f"Samples: {name}"] = compute_dihedrals(ck["samples_nm"])
    viz.plot_density_grid({k: (v[:, 0], v[:, 1]) for k, v in angles.items()},
                          save="aldp_ramachandran.png")
    print("saved aldp_ramachandran.png")

    print(f"\n{'':28s}{'JS':>8s}{'PMF err':>10s}{'params':>10s}{'train min':>11s}")
    ref = angles["Data (test)"].numpy()
    for name, (_, ck) in models.items():
        s = angles[f"Samples: {name}"].numpy()
        print(f"{name:28s}{js_distance(s, ref):8.4f}{pmf_error(s, ref):10.3f}"
              f"{ck['n_params']:10d}{ck['train_seconds'] / 60:11.1f}")

    # 3) Equivariance: 0 means perfectly equivariant. The model sees normalized
    #    coordinates, so we divide by the same scale as in training.
    print("\nequivariance error ||s(Rx,t) - R s(x,t)|| / ||s(x,t)||")
    print(f"{'t':>8s}" + "".join(f"{name:>22s}" for name in names))
    for t in EQUIVARIANCE_TIMES:
        row = f"{t:8g}"
        for name, (model, ck) in models.items():
            X = test[:a.n_eq] / ck["scale"]
            row += f"{equivariance_error(model, X, t):22.4f}"
        print(row)


if __name__ == "__main__":
    main()
