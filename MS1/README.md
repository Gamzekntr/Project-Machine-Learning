# Milestone 1: Data and Prototype

Machine Learning Project, based on *Consistent Sampling and Simulation: Molecular Dynamics with
Energy-Based Diffusion Models* (Plainer, Wu, Klein, Günnemann, Noé, NeurIPS 2025, arXiv:2506.17139).

In this milestone we get to know the data and build a first prototype:

1. the **Müller–Brown potential** and its analytic **force**, checked against `torch.autograd`,
2. a generic **underdamped Langevin integrator** used to simulate the Müller–Brown system, which produces the toy training data,
3. a simple **energy-based Variance-Preserving (VP) diffusion model**: an MLP outputs a scalar energy and the score is its negative gradient. It is trained with denoising score matching and sampled with Euler–Maruyama,
4. **loading and analysing the Alanine Dipeptide dataset** (bgmol `AImplicitUnconstrained`): the backbone dihedrals φ/ψ in PyTorch, Ramachandran plots, metastable states and molecular geometries.

`exe.py` is the main executable. It runs the whole pipeline from start to finish:
data → simulation → training → sampling → density plots → Alanine Dipeptide analysis.

---

## Folder structure

```
MS1/
├── exe.py                  # main executable: runs the whole Milestone 1 pipeline
│
├── mueller_brown.py        # mueller_brown_potential, mueller_brown_force (analytic), autograd check
├── langevin.py             # langevin_integrator (generic force_fn), random_velocities
├── run_md.py               # Müller–Brown MD simulation that creates the toy training data
├── data.py                 # load_data("toy" | "aldp", transformation=...), get_split, AldpEnergy
├── bgmol_compat.py         # small patch so bgmol works with current mdtraj
├── transforms.py           # transformations that can be passed to load_data
├── dihedrals.py            # compute_dihedrals: backbone φ, ψ in PyTorch (differentiable)
├── model.py                # Model (energy-based VP diffusion), Normalizer, DSM loss, train, sample_iid
├── metrics.py              # histograms, Jensen–Shannon, KL, Wasserstein, PMF error
├── analysis.py             # metastable-state assignment, populations, transitions, autocorrelation
├── viz.py                  # energy maps, 2D densities, molecule plots (matplotlib / nglview)
├── plotting.py             # Ramachandran and time-series plots
│
├── run_toy.py              # (optional) stand-alone toy training script that saves its figure
├── aldp_overview.py        # (optional) creates the Alanine Dipeptide figures and numbers for the report
│
├── data/
│   ├── mueller_brown_samples.npy   # toy training data, 100 000 × 2 (created by run_md.py / exe.py)
│   └── mueller_brown_samples.pt    # same samples + full trajectory + simulation settings
│
├── tests/
│   ├── test_data_transforms_metrics.py   # data loading, splits, transforms, metrics (offline)
│   ├── test_dihedrals.py                 # compute_dihedrals vs. mdtraj
│   └── check_force_field.py              # checks the ALDP force field against the stored energies
│
├── requirements.txt
└── README.md
```

All modules import each other directly (`from data import load_data`), and every path is
relative to the file it is used in. You can therefore start the scripts from any working directory.

---

## Installation

**Python 3.10 or 3.11 is required**, because `bgmol` does not install on Python 3.12 or newer.

```bash
cd MS1
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs `bgflow` and `bgmol` directly from GitHub, so the installation needs
internet access. `nglview` is optional. It is only needed for the interactive 3D molecule view in
`viz.py`. The static matplotlib molecule plots work without it.

---

## How to run

### Main executable

```bash
cd MS1
python exe.py
```

On a cluster node without a display, use a non-interactive matplotlib backend:

```bash
MPLBACKEND=Agg python exe.py
```

With `MPLBACKEND=Agg` the script runs completely and prints all numbers (energies, force checks,
populations, JS distances, shapes). However, the figures are only *shown* with `plt.show()` and are
**not saved to files**. To look at the figures, run `exe.py` on a machine with a display. Another
option is to open it in VS Code or Jupyter: the file is split into `# %%` cells, so it can be run
cell by cell in an interactive window. The scripts `run_toy.py` and `aldp_overview.py` below
write their figures to disk.

`exe.py` runs the following steps:

| Step | What it does | Output / notes |
|---|---|---|
| 1. Müller–Brown potential | evaluates U(x) on batches and at the 3 minima and 2 saddle points; energy map | printed energies, figures |
| 2. Müller–Brown force | analytic F = −∇U; compared with `torch.autograd` on 10 000 points; force at the stationary points; force-field plot | max. difference to autograd (≈ 0) |
| 3. Langevin simulation | test trajectories that start in A, B and C (1 000 and 20 000 steps); then the full MD run that creates the training data; population of each minimum over time; histogram vs. exact Boltzmann density | **overwrites `data/mueller_brown_samples.{npy,pt}`** (≈ 1 min) |
| 4. Diffusion model | builds `Model(dim=2, hidden_dim=128, n_layers=3)`, normalises the data, trains 40 epochs with DSM, generates 30 000 samples with Euler–Maruyama (500 steps) | loss curve, density plots, JS distance and populations vs. exact |
| 5. Alanine Dipeptide | loads the bgmol dataset, computes φ/ψ (and checks that gradients flow through them), Ramachandran plot, populations of the metastable states, angle time series, one geometry per state | **downloads the dataset on the first run** |

**Alanine Dipeptide data location.** On the first call, `load_data("aldp")` downloads the dataset
with bgmol and caches it as `.npy` files under `~/pml-data/AImplicitUnconstrained/`. The cached
files are reused on later runs. To use another directory (e.g. a scratch disk on the cluster):

```bash
export PML_DATA=/path/to/scratch/pml-data
```

To read the Müller–Brown samples from another file, set the environment variable `MB_SAMPLES`.

### Other scripts

```bash
python run_md.py                    # only regenerate the Müller–Brown training data → data/
python run_toy.py --epochs 20       # quick toy training run → toy_results.png, toy_model.pt (in the current dir)
python run_toy.py                   # default: 150 epochs
python aldp_overview.py             # ALDP report figures → figures/*.pdf, aldp_numbers.tex, aldp_summary.txt
```

### Tests

```bash
python tests/test_data_transforms_metrics.py   # offline, uses small fake datasets
python tests/test_dihedrals.py                 # needs mdtraj
python tests/check_force_field.py              # needs the downloaded ALDP data
```

---

## Using the main functions

```python
from mueller_brown import mueller_brown_potential, mueller_brown_force
from langevin import langevin_integrator, random_velocities
from data import load_data, get_split
from dihedrals import compute_dihedrals
from transforms import aldp_transform, fit_scale
from model import Model, Normalizer, train, sample_iid

U = mueller_brown_potential(x)                 # x: (N, 2) -> (N,)
F = mueller_brown_force(x)                     # (N, 2), analytic

traj = langevin_integrator(x0, v0, mueller_brown_force, dt=0.005, n_steps=10_000,
                           kT=23.0, gamma=1.0, mass=0.5, save_every=10)   # any force_fn works

for x in load_data("toy"):                     # (1024, 2) batches from data/mueller_brown_samples.npy
    ...
for x in load_data("aldp"):                    # (1024, 22, 3) atom positions in nm
    angles = compute_dihedrals(x)              # (1024, 2): φ, ψ in radians

sub = get_split("aldp", "train", n_samples=50_000)
sigma = fit_scale(sub[:, [4, 6, 8, 14, 16]])
train_data = load_data("aldp", transformation=aldp_transform(sigma), n_samples=50_000, n_epochs=None)
```

---

## Design choices

**Müller–Brown simulation** (`run_md.py`, following Appendix C.4 of the paper):
kT = 23 (in the energy units of the potential, chosen so that transitions between the minima happen), dt = 0.005,
mass = 0.5 and friction γ = 1 (the paper does not give γ). 100 independent particles start in
minimum A and are simulated for 52 000 steps each. The first 2 000 steps are dropped as burn-in, and
one frame is kept every 50 steps. This gives 1 000 frames × 100 particles = **100 000 samples**.

**Langevin integrator** (`langevin.py`): the same update rule as OpenMM's `LangevinIntegrator`
(an exact Ornstein–Uhlenbeck velocity update, followed by a position step). `force_fn` is any function
`(N, D) -> (N, D)`, so the trained model can be plugged in later.

**Diffusion model** (`model.py`): the network works on normalised coordinates
x_n = (x − μ) / scale (`Normalizer`), because the VP schedule assumes data with roughly unit variance.
The MLP takes (x, t) as input and returns a dimensionless energy E_θ (in units of kT). The score is
−∇ₓE_θ, computed with `torch.autograd.grad(create_graph=True)`. The physical force follows as
F = (kT / scale) · s_θ(x_n, t → 0).

**Data splits** (`data.py`): neighbouring MD frames are strongly correlated. Train, validation and
test are therefore consecutive blocks of the trajectory (80 / 10 / 10 %) instead of random subsets.
For Alanine Dipeptide, 1 ns of frames is dropped between the blocks.

**Evaluation** (`metrics.py`): Jensen–Shannon distance between 2D histograms and the exact
Boltzmann density exp(−U/kT) (Müller–Brown) or a reference MD histogram (Alanine Dipeptide).
Populations of the metastable states, KL divergence, Wasserstein distance and PMF error are also available.

---

## References

- Plainer et al., *Consistent Sampling and Simulation: Molecular Dynamics with Energy-Based Diffusion Models*, NeurIPS 2025. Code: https://github.com/noegroup/ScoreMD
- Müller & Brown, *Theoretica Chimica Acta* 53, 1979
- bgmol: https://github.com/noegroup/bgmol
- Ho et al., *Denoising Diffusion Probabilistic Models*, NeurIPS 2020; Song et al., *Score-Based Generative Modeling through SDEs*, ICLR 2021
