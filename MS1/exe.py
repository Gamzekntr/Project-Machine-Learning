# %% [markdown]
# # Milestone 1 playground
# 
# Goal of Milestone 1: *become familiar with the data and train a simple prototype model.*
# The notebook follows the task sentence step by step:
# 
# 1. The Müller–Brown potential
# 2. The Müller–Brown force
# 3. Simulation with a simple Langevin integrator (→ toy training data)
# 4. Training a simple diffusion model
# 5. Loading and analysing the Alanine Dipeptide dataset

# %% [markdown]
# ### Setup
# Imports from the project files in this folder and a few shared constants
# (`KT` = temperature of the toy system, `EXTENT` = plotting window).

# %%
import os
os.environ["OMP_NUM_THREADS"] = "1"   # avoids an OpenMP crash between torch and openmm/mdtraj on macOS

import numpy as np
import torch
import matplotlib.pyplot as plt

from mueller_brown import mueller_brown_potential, mueller_brown_force, check_force_with_autograd
from langevin import langevin_integrator, random_velocities
from data import load_data, get_split
from model import Model, Normalizer, train, sample_iid, T_EPS
import run_md, metrics, viz, plotting, analysis
from dihedrals import compute_dihedrals


torch.manual_seed(0)
KT = 23          # temperature of the toy system (kT = 23)
EXTENT = (-1.8, 1.3, -0.5, 2.2)

# %% [markdown]
# ---
# ## 1. The Müller–Brown potential
# 
# A 2D toy energy landscape with three minima. `mueller_brown_potential(x)` takes a batch of points
# of shape (N, 2) and returns the energy U(x) of shape (N,).

# %%
x = torch.randn(4, 2)
print("input shape: ", tuple(x.shape))
print("U(x) shape:  ", tuple(mueller_brown_potential(x).shape))

# %% [markdown]
# The known stationary points of the surface (literature values): three minima A, B, C and two saddle points.
# We print their energies.

# %%
stationary = {"A (min)": (-0.558, 1.442), "B (min)": (0.623, 0.028), "C (min)": (-0.050, 0.467),
              "S1 (saddle)": (-0.822, 0.624), "S2 (saddle)": (0.212, 0.293)}
pts = torch.tensor(list(stationary.values()))
for name, U_val in zip(stationary, mueller_brown_potential(pts)):
    print(f"{name:12s} U = {U_val:7.1f}")

# %% [markdown]
# **The energy surface on its own.** Colour = U(x)/kT, shifted so the lowest point is 0.
# Dark = low energy (valleys, where the particle likes to be), bright = high energy.
# Everything above 10 kT is drawn in the same colour.

# %%
E = viz.energy_grid(lambda p: mueller_brown_potential(torch.as_tensor(p)) / KT, EXTENT)

# %% [markdown]
# **The same surface with the stationary points** – minima (★) and saddle points (×).

# %%
ax, _ = viz.plot_energy_map(E, EXTENT, title=r"$U(x)/k_BT$ with stationary points")
for name, (px, py) in stationary.items():
    ax.plot(px, py, "w*" if "min" in name else "wx", ms=10)
    ax.annotate(name.split()[0], (px, py), xytext=(5, 5), textcoords="offset points", color="w")
plt.show()

# %% [markdown]
# ---
# ## 2. The Müller–Brown force
# 
# The force is the negative gradient F(x) = −∇U(x). `mueller_brown_force(x)` computes it with a
# hand-derived (analytic) formula and returns shape (N, 2).

# %%
x = torch.randn(4, 2)
print("F(x) shape:", tuple(mueller_brown_force(x).shape))

# %% [markdown]
# **Check against autograd.** On 10 000 random points (double precision) we compare the analytic force with
# −∇U computed by `torch.autograd`. The difference should be ~0.

# %%
points = torch.rand(10_000, 2, dtype=torch.float64) * 3 - torch.tensor([1.8, 0.5])
print("largest difference to autograd:", check_force_with_autograd(points))

# %% [markdown]
# **Check at the stationary points.** At minima and saddle points the force must be (close to) zero.

# %%
for name, F in zip(stationary, mueller_brown_force(pts)):
    print(f"{name:12s} |F| = {F.norm():.2f}")

# %% [markdown]
# **Force field.** Arrows show the direction of F(x) = −∇U(x) on a coarse grid. Every arrow points
# "downhill", towards the nearest valley. Grey lines are energy contours (1 kT apart). The force strength varies by orders of magnitude, so all arrows
# have the same length and the **colour** shows the strength |F| (log scale). Near the minima and saddle
# points the force is weak (dark arrows).

# %%
gx, gy = np.meshgrid(np.linspace(EXTENT[0], EXTENT[1], 25), np.linspace(EXTENT[2], EXTENT[3], 22))
grid = torch.tensor(np.stack([gx.ravel(), gy.ravel()], 1), dtype=torch.float32)
F = mueller_brown_force(grid).numpy()
F_norm = np.linalg.norm(F, axis=1)
direction = F / F_norm[:, None]                      # unit vectors -> all arrows equally long

fig, ax = plt.subplots(figsize=(6, 4.8))
xs, ys = np.linspace(EXTENT[0], EXTENT[1], 200), np.linspace(EXTENT[2], EXTENT[3], 200)
ax.contour(xs, ys, E, levels=np.arange(0, 10, 1), colors="grey", linewidths=0.6)   # energy contour lines, 1 kT apart
q = ax.quiver(gx.ravel(), gy.ravel(), direction[:, 0], direction[:, 1], np.log10(F_norm),
              cmap="viridis", scale=35, width=0.004)
ax.set_aspect("equal"); ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
ax.set_title(r"Force field $F(x) = -\nabla U(x)$")
plt.colorbar(q, ax=ax, fraction=0.046, pad=0.03).set_label(r"$\log_{10}|F|$")
for name, (px, py) in stationary.items():
    ax.plot(px, py, "r*" if "min" in name else "rx", ms=10)
plt.show()

# %% [markdown]
# ---
# ## 3. Simulation with a simple Langevin integrator
# 
# `langevin_integrator(x0, v0, force_fn, dt, n_steps, kT, gamma, mass, save_every)` simulates underdamped
# Langevin dynamics. `force_fn` can be any force function (later: the force of the trained model).
# It returns the trajectory with shape (saved steps, particles, 2).
# 
# **A short test run:** 3 particles starting in minimum A.

# %%
#x0, v0: starting positions and velocities, each of shape (N, D). N is the number of particles, D the number of dimensions (2 for Müller-Brown). 
# Each row is one independent particle, and they all move at the same time.
x0 = torch.tensor([[-0.558, 1.442]]).repeat(3, 1)          # start in minimum A
v0 = random_velocities(3, 2, kT=KT, mass=0.5, seed=0)
print(x0)
print(v0)

# %%
traj = langevin_integrator(x0, v0, mueller_brown_force, dt=0.005, n_steps=10_00,
                           kT=KT, gamma=1.0, mass=0.5, save_every=10, seed=0)
print("trajectory shape:", tuple(traj.shape))
print("all 3 particles at the first saved frame:", traj[0])
print("where they ended up:", traj[-1])       

# %% [markdown]
# **Plotting the test run clearly.** One panel per particle. The line is the path, its colour shows
# time (dark = beginning, yellow = end), ● marks the start and ■ the end. The title says in which
# minimum the particle ended up (nearest minimum).

# %%
from matplotlib.collections import LineCollection

minima = torch.tensor([stationary["A (min)"], stationary["B (min)"], stationary["C (min)"]])
MIN_NAMES = ["A", "B", "C"]

def nearest_minimum(x):
    """Name of the closest minimum (A/B/C) for each point, x of shape (N, 2)."""
    idx = torch.cdist(torch.as_tensor(x, dtype=torch.float32), minima).argmin(1)
    return [MIN_NAMES[i] for i in idx]

def plot_path(ax, path, title=""):
    """Draw one particle's path (frames, 2) on the energy map: colour = time, ● start, ■ end."""
    path = np.asarray(path)
    viz.plot_energy_map(E, EXTENT, ax=ax, colorbar=False)
    segments = np.stack([path[:-1], path[1:]], axis=1)
    lc = LineCollection(segments, cmap="viridis", linewidth=0.8)
    lc.set_array(np.linspace(0, 1, len(segments)))
    ax.add_collection(lc)
    ax.plot(*path[0], "o", color="lime", mec="k", ms=8, label="start")
    ax.plot(*path[-1], "s", color="red", mec="k", ms=8, label="end")
    for name, (mx, my) in zip(MIN_NAMES, minima.tolist()):
        ax.annotate(name, (mx, my), xytext=(-12, 6), textcoords="offset points", color="w", fontweight="bold")
    ax.set_xlim(EXTENT[:2]); ax.set_ylim(EXTENT[2:])     # keep the same window even if a path leaves it
    ax.set_title(title, fontsize=10)

# prepend the start position: the integrator only returns the frames *after* step 0
full = torch.cat([x0[None], traj])                   # (frames, particles, 2)
end_basin = nearest_minimum(full[-1])

fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
for p in range(3):
    plot_path(axs[p], full[:, p], f"particle {p}: A → {end_basin[p]}")
axs[0].legend(loc="lower left", fontsize=8)
plt.show()

# %% [markdown]
# **Start in each minimum, for two simulation lengths.** One particle starts in A, one in B, one in C.
# We run a short (1 000 steps, t = 5) and a long (20 000 steps, t = 100) simulation.
# Short runs usually stay in their starting valley; in long runs the particles have time to cross
# a barrier into another valley.

# %%
x0_abc = minima.clone()                              # particle 0 in A, 1 in B, 2 in C
v0_abc = random_velocities(3, 2, kT=KT, mass=0.5, seed=1)

fig, axs = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
for row, n_steps in enumerate([1_000, 20_000]):
    tr = langevin_integrator(x0_abc, v0_abc, mueller_brown_force, dt=0.005, n_steps=n_steps,
                             kT=KT, gamma=1.0, mass=0.5, save_every=10, seed=0)
    tr = torch.cat([x0_abc[None], tr])
    ends = nearest_minimum(tr[-1])
    print(f"{n_steps:6d} steps:", ",  ".join(f"start {s} → end {e}" for s, e in zip(MIN_NAMES, ends)))
    for p in range(3):
        plot_path(axs[row, p], tr[:, p], f"{n_steps:,} steps: start {MIN_NAMES[p]} → end {ends[p]}")
axs[0, 0].legend(loc="lower left", fontsize=8)
plt.show()

# %% [markdown]
# **Create the toy training data.** 100 particles, 52 000 steps (kT = 23, dt = 0.005, mass = 0.5, γ = 1).
# The first 2 000 steps are dropped (equilibration) and every 50th step is kept.
# Saved to `data/mueller_brown_samples.npy` (same as `python run_md.py`).

# %% [markdown]
# **What `run_md` does, step by step**
# 
# 1. **Start:** all 100 particles are placed in minimum A, with random velocities that match kT = 23.
#    They do not interact – it is simply 100 independent simulations run at the same time.
# 2. **Simulate** 52 000 Langevin steps (dt = 0.005, so a time of 260 per particle).
#    Saving every step would give very similar (correlated) neighbouring points, so only every 50th step is
#    kept → 52 000 / 50 = **1 040 frames** per particle.
# 3. **Drop the burn-in:** at the beginning all particles are still near A, which is not yet the
#    equilibrium distribution. The first 2 000 steps (= 2 000 / 50 = 40 frames) are removed → **1 000 frames**.
#    The trajectory now has shape (1 000 frames, 100 particles, 2).
# 4. **Flatten:** for training, the time order does not matter – we only need many points x ~ exp(−U/kT).
#    `save_samples` reshapes (1 000, 100, 2) → (100 000, 2) and saves it to `data/mueller_brown_samples.npy`
#    (plus a `.pt` file with the trajectory and all settings).
# 
# This takes about a minute. The check below shows the samples cover all three minima.

# %%
trajectory = run_md.run_simulation()
samples = run_md.save_samples(trajectory)
print("trajectory (frames, particles, 2):", tuple(trajectory.shape))
print("samples:", tuple(samples.shape))

# %%
# Where are the particles over time? Fraction of the 100 particles in each minimum per frame.
basins = torch.cdist(trajectory, minima.expand(len(trajectory), -1, -1)).argmin(-1)   # (frames, particles)
t_axis = (np.arange(len(trajectory)) + 40) * 50 * 0.005                                   # time incl. burn-in
for k, name in enumerate(MIN_NAMES):
    plt.plot(t_axis, (basins == k).float().mean(1), label=name)
plt.xlabel("simulation time"); plt.ylabel("fraction of particles"); plt.legend(); plt.title("Population of each minimum over time")
plt.show()

# %% [markdown]
# **Read the data back with `load_data`.** It returns a generator over batches of the training split.
# Train / val / test are consecutive 80 / 10 / 10 % blocks.

# %%
first = next(load_data("toy", batch_size=1024))
print("first batch:", tuple(first.shape), first.dtype)
for split in ["train", "val", "test"]:
    print(f"{split:5s}:", get_split("toy", split).shape)

# %% [markdown]
# **Simulation vs. exact Boltzmann density.** Histogram of the samples next to the exact exp(−U/kT),
# and the Jensen–Shannon (JS) distance between them (0 = identical).

# %%
RANGE = ((EXTENT[0], EXTENT[1]), (EXTENT[2], EXTENT[3]))
exact = metrics.boltzmann_bin_probabilities(mueller_brown_potential, RANGE, kT=KT)

def js_to_exact(x):
    return metrics.js_distance_counts(metrics.histogram_2d(x, range=RANGE), exact * len(x))

fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
viz.plot_density_xy(samples, ax=axs[0], extent=EXTENT, title="MD samples", colorbar=False)
viz.plot_energy_map(E, EXTENT, ax=axs[1], title="exact U/kT")
plt.show()
print("JS(MD samples, exact):", round(js_to_exact(samples.numpy()), 4))

# %% [markdown]
# **Are all minima visited?** Each point is assigned to its nearest minimum; we compare the fraction of
# time spent in A, B, C with the exact populations.

# %%
minima = torch.tensor([stationary["A (min)"], stationary["B (min)"], stationary["C (min)"]])

def populations(x, weights=None):
    basin = torch.cdist(torch.as_tensor(x, dtype=torch.float32), minima).argmin(1)
    return np.bincount(basin.numpy(), weights=weights, minlength=3) / (len(x) if weights is None else weights.sum())

g = torch.stack(torch.meshgrid(torch.linspace(-1.8, 1.3, 400), torch.linspace(-0.5, 2.2, 400), indexing="ij"), -1).reshape(-1, 2)
U = mueller_brown_potential(g)
exact_pop = populations(g, weights=torch.exp(-(U - U.min()) / KT).numpy())
print("            A      B      C")
print("exact  ", exact_pop.round(3))
print("MD     ", populations(samples).round(3))

# %% [markdown]
# ---
# ## 4. Training a simple diffusion model
# 
# **The model.** `Model(dim, hidden_dim, n_layers)` is an MLP with input (x, t) and one scalar output, the energy.
# `model.energy(x, t)` → E_θ(x, t), shape (N,). `model(x, t)` → score −∇ₓE_θ, shape (N, dim).

# %%
model = Model(dim=2, hidden_dim=128, n_layers=3)
x, t = torch.randn(5, 2), torch.rand(5)
print("energy:", tuple(model.energy(x, t).shape), "  score:", tuple(model(x, t).shape))

# %% [markdown]
# **Training.** Normalise the data (`Normalizer`: subtract mean, divide by one length scale),
# then train with the denoising score matching loss. 40 epochs here (`run_toy.py` uses 150).

# %%
x_train = torch.as_tensor(get_split("toy", "train"))
norm = Normalizer(x_train)
losses = train(model, norm.to_norm(x_train), epochs=40, batch_size=1024)

plt.semilogy(losses); plt.xlabel("epoch"); plt.ylabel("DSM loss"); plt.show()

# %% [markdown]
# **Sampling.** Generate 30 000 new points with Euler–Maruyama on the reverse SDE and convert back to physical units.

# %%
generated = norm.to_phys(sample_iid(model, 30_000, n_steps=500, seed=0)).numpy()
print("generated:", generated.shape)

# %% [markdown]
# **Density plots.** Test MD data, generated samples, learned energy E_θ(x, t→0) and the exact U/kT side by side.

# %%
x_test = get_split("toy", "test")
learned_E = viz.energy_grid(lambda p: model.energy(norm.to_norm(torch.as_tensor(p)), T_EPS).detach(), EXTENT)

fig, axs = plt.subplots(1, 4, figsize=(17, 3.8), constrained_layout=True)
viz.plot_density_xy(x_test, ax=axs[0], extent=EXTENT, title="MD (test split)", colorbar=False)
viz.plot_density_xy(generated, ax=axs[1], extent=EXTENT, title="generated", colorbar=False)
viz.plot_energy_map(learned_E, EXTENT, ax=axs[2], title=r"learned $E_\theta(x, t\to 0)$", colorbar=False)
viz.plot_energy_map(E, EXTENT, ax=axs[3], title="exact U/kT")
plt.show()

# %% [markdown]
# **Evaluation.** JS distance to the exact density and the populations of the minima, compared with MD.

# %%
print("JS(generated, exact):", round(js_to_exact(generated), 4))
print("JS(MD train,  exact):", round(js_to_exact(x_train[:30_000].numpy()), 4), "(same number of samples, for comparison)")
print("populations exact    ", exact_pop.round(3))
print("populations generated", populations(generated).round(3))

# %% [markdown]
# ---
# ## 5. Load and analyse the Alanine Dipeptide dataset
# 
# **Loading.** `load_data("aldp")` downloads the bgmol `AImplicitUnconstrained` dataset on first use
# (needs bgmol, Python 3.10/3.11) and yields batches of atom positions, shape (batch, 22 atoms, 3) in nm.

# %%
batch = next(load_data("aldp", batch_size=1024))
print("batch:", tuple(batch.shape), "(frames, atoms, xyz) in nm")
x_aldp = get_split("aldp", "all")
print("all frames:", x_aldp.shape)

# %% [markdown]
# **Dihedral angles.** `compute_dihedrals(positions)` returns the backbone angles (φ, ψ) in radians, shape (N, 2).
# It is written in PyTorch, so we can also take gradients through it.

# %%
angles = compute_dihedrals(torch.from_numpy(x_aldp)).numpy()
phi, psi = angles[:, 0], angles[:, 1]
print("angles:", angles.shape)

pos = batch[:4].clone().requires_grad_(True)
compute_dihedrals(pos).sum().backward()
print("gradient shape:", tuple(pos.grad.shape))

# %% [markdown]
# **Ramachandran plot.** Free energy as a function of (φ, ψ) with the four metastable states, and their populations.

# %%
fig, ax = plt.subplots(figsize=(5, 4.3))
plotting.plot_ramachandran(ax, phi, psi, vmax=10)
plt.show()
states = analysis.assign_states(phi, psi)
print(dict(zip(analysis.STATE_NAMES, analysis.state_populations(states).round(4))))

# %% [markdown]
# **Angles over time.** Whole trajectory (left) and the first 5 ns (right); one frame = 1 ps.

# %%
t_ns = np.arange(len(phi)) / 1000
fig, axs = plt.subplots(2, 2, figsize=(13, 4), sharey=True, constrained_layout=True)
plotting.plot_angle_timeseries(axs[0, 0], t_ns[::50], phi[::50], r"$\phi$")
plotting.plot_angle_timeseries(axs[1, 0], t_ns[::50], psi[::50], r"$\psi$", color="C1")
plotting.plot_angle_timeseries(axs[0, 1], t_ns[:5000], phi[:5000], r"$\phi$", s=1)
plotting.plot_angle_timeseries(axs[1, 1], t_ns[:5000], psi[:5000], r"$\psi$", color="C1", s=1)
axs[1, 0].set_xlabel("time / ns"); axs[1, 1].set_xlabel("time / ns")
plt.show()

# %% [markdown]
# **Molecular geometries.** One frame from each metastable state.

# %%
frames = [x_aldp[np.flatnonzero(states == k)[0]] for k in range(4)]
viz.plot_molecule_mpl(np.stack(frames), titles=list(analysis.STATE_NAMES))
plt.show()


