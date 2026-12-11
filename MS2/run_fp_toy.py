"""Train the MS1 MLP on Mueller-Brown with / without Fokker-Planck regularization.

python MS2/run_fp_toy.py --alpha 0      --out mb_dsm.pt
python MS2/run_fp_toy.py --alpha 5e-4   --out mb_fp.pt
python MS2/run_fp_toy.py --compare mb_dsm.pt mb_fp.pt
"""
import argparse
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "MS1")]

from data import load_data
from model import Model, Normalizer, collect
from MS2.fokker_planck import train_fp, fp_error_curve

TS = [2e-3, 5e-3, 1e-2, 3e-2, 0.1, 0.3, 0.6, 0.9]


def load(path):
    ck = torch.load(path, map_location="cpu")
    a = ck["args"]
    m = Model(2, a["hidden"], a["layers"]).double()
    m.load_state_dict(ck["model"])
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--alpha", type=float, default=5e-4)
    p.add_argument("--fp-t-max", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=180)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--hidden", type=int, default=92)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--n-train", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="mb_fp.pt")
    p.add_argument("--compare", nargs="+", default=None)
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    x_phys = collect(load_data("toy"), a.n_train)
    norm = Normalizer(x_phys)
    data = norm.to_norm(x_phys).double()

    if a.compare:
        torch.manual_seed(0)
        print("t      " + "  ".join(f"{pathlib.Path(f).stem:>10s}" for f in a.compare))
        curves = [fp_error_curve(load(f), data, TS) for f in a.compare]
        for i, t in enumerate(TS):
            print(f"{t:<6g} " + "  ".join(f"{c[i]:10.3f}" for c in curves))
        return

    model = Model(2, a.hidden, a.layers).double()
    hist = train_fp(model, data, epochs=a.epochs, batch_size=a.batch,
                    alpha=a.alpha, fp_t_max=a.fp_t_max)
    torch.save({"model": model.state_dict(), "mu": norm.mu, "scale": norm.scale,
                "args": vars(a), "history": hist}, a.out)
    print("saved", a.out)
    print("FP error (RMS residual):", {t: round(e, 3) for t, e in zip(TS, fp_error_curve(model, data, TS))})


if __name__ == "__main__":
    main()
