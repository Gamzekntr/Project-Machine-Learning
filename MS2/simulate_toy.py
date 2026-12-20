"""Langevin simulation on Mueller-Brown with the analytical force and the learned forces,
next to iid diffusion samples of the same models.

python MS2/simulate_toy.py --models mb_dsm.pt mb_fp.pt --names "no FP" "FP"
"""
import argparse
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "MS1")]

import viz
from data import load_data
from langevin import langevin_integrator, random_velocities
from model import Model, Normalizer, collect, sample_iid, T_EPS
from mueller_brown import mueller_brown_force, mueller_brown_potential
from metrics import js_distance, pmf_error


def load_checkpoint(path, dtype=torch.float64):
    ck = torch.load(path, map_location="cpu")
    a = ck["args"]
    model = Model(2, a["hidden"], a["layers"]).to(dtype)
    model.load_state_dict(ck["model"])
    model.eval()
    norm = Normalizer.__new__(Normalizer)
    norm.mu, norm.scale = ck["mu"].to(dtype), float(ck["scale"])
    return model, norm


def learned_force(model, t_min, kT, norm):
    """F(x) = kT * grad_x log p = (kT / scale) * s_theta(x_norm, t_min), in physical units."""
    def force(x):
        xn = norm.to_norm(x.to(norm.mu.dtype))
        return (kT / norm.scale * model(xn, t_min, create_graph=False).detach()).to(x.dtype)
    return force


def simulate(force_fn, x0, a):
    v0 = random_velocities(x0.shape[0], 2, kT=a.kT, mass=a.mass, seed=a.seed).to(x0.dtype)
    traj = langevin_integrator(x0, v0, force_fn, dt=a.dt, n_steps=a.n_steps, kT=a.kT,
                               gamma=a.gamma, mass=a.mass, save_every=a.save_every, seed=a.seed)
    traj = traj[a.burn_in // a.save_every:]
    if not torch.isfinite(traj).all():
        print("  warning: simulation diverged (NaN/inf)")
    return traj.reshape(-1, 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--names", nargs="+", default=None)
    p.add_argument("--t-min", type=float, default=T_EPS)
    p.add_argument("--kT", type=float, default=23.0)
    p.add_argument("--dt", type=float, default=0.005)
    p.add_argument("--mass", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--n-particles", type=int, default=100)
    p.add_argument("--n-steps", type=int, default=52_000)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--burn-in", type=int, default=2_000)
    p.add_argument("--n-iid", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="mb_simulation.png")
    a = p.parse_args()
    names = a.names or [pathlib.Path(m).stem for m in a.models]
    torch.manual_seed(a.seed)

    ref = collect(load_data("toy")).double()
    x0 = ref[torch.randperm(len(ref))[:a.n_particles]]

    print("simulating: analytical force")
    sims = {"Reference (data)": ref, "Sim: analytical": simulate(mueller_brown_force, x0.float(), a).double()}
    iids = {}
    for name, path in zip(names, a.models):
        model, norm = load_checkpoint(path)
        print(f"simulating: {name}")
        sims[f"Sim: {name}"] = simulate(learned_force(model, a.t_min, a.kT, norm), x0, a)
        print(f"iid sampling: {name}")
        iids[f"iid: {name}"] = norm.to_phys(sample_iid(model.float(), a.n_iid, seed=a.seed).double())

    lo, hi = np.percentile(ref.numpy(), 0.1, axis=0), np.percentile(ref.numpy(), 99.9, axis=0)
    pad = 0.15 * (hi - lo)
    extent = (lo[0] - pad[0], hi[0] + pad[0], lo[1] - pad[1], hi[1] + pad[1])
    rng = ((extent[0], extent[1]), (extent[2], extent[3]))

    def finite(s):
        return s[torch.isfinite(s).all(-1)].numpy()

    def row(label, p_samples, q_samples):
        print(f"{label:24s}{pmf_error(p_samples, q_samples, range=rng):10.3f}"
              f"{js_distance(p_samples, q_samples, range=rng):10.4f}")

    ref_np = finite(ref)
    print(f"\n{'':24s}{'PMF err':>10s}{'JS':>10s}   (vs reference data)")
    for k, s in {**sims, **iids}.items():
        if not k.startswith("Reference"):
            row(k, finite(s), ref_np)

    # consistency: does Langevin simulation recover the same distribution as
    # diffusion sampling for the SAME model?  p(x) vs p_0(x), Eq. 7
    print(f"\n{'':24s}{'PMF err':>10s}{'JS':>10s}   (sim vs own iid = consistency)")
    for name in names:
        row(name, finite(sims[f"Sim: {name}"]), finite(iids[f"iid: {name}"]))

    datasets = {**sims, **iids}
    datasets = {k: v[torch.isfinite(v).all(-1)].float() for k, v in datasets.items()}
    viz.plot_density_xy_grid(datasets, extent=extent, ncols=len(sims),
                             potential_fn=mueller_brown_potential, kT=a.kT, save=a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()