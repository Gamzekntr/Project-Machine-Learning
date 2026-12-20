# %% [markdown]
# # Milestone 2: main executable
#
# This file runs the whole Milestone 2 pipeline, one step after the other:
#
# 0. Sanity checks (rotations and Fokker-Planck code)
# 1. Toy system (Mueller-Brown): train two models, with and without Fokker-Planck regularization
# 2. Toy system: compare the two models (Fokker-Planck error)
# 3. Toy system: simulate with the learned forces and compare with diffusion sampling
# 4. Alanine Dipeptide: train the graph transformer, with and without random rotations
# 5. Alanine Dipeptide: analyse both models (Ramachandran plot, JS / PMF error, equivariance,
#    chirality and bond lengths of the generated molecules)
#
# Each step simply starts one of the scripts in this folder. The scripts can also be run
# on their own (see README.md).
#
# How to run:
#     python exe.py            # full run, results are saved in this folder (MS2/)
#     python exe.py --quick    # short test run (a few minutes), results go to MS2/quick_run/

# %% [markdown]
# ### Setup

# %%
import os
import subprocess
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"   # avoids an OpenMP crash between torch and openmm/mdtraj on macOS

MS2_FOLDER = Path(__file__).resolve().parent

# Quick mode: tiny settings, only to check that everything runs. The numbers are NOT meaningful.
QUICK = "--quick" in sys.argv

# All results (models, figures) are saved in this folder.
if QUICK:
    OUT = MS2_FOLDER / "quick_run"
    OUT.mkdir(exist_ok=True)
else:
    OUT = MS2_FOLDER


def run(script, *arguments):
    """Start one of the MS2 scripts with the given arguments and wait until it is done.
    Stops the whole pipeline if the script fails."""
    command = [sys.executable, str(MS2_FOLDER / script)] + [str(a) for a in arguments]
    print("\n>>> python", script, *arguments, flush=True)
    subprocess.run(command, cwd=OUT, check=True)   # cwd=OUT: figures are saved in OUT


def needs_training(model_file):
    """In a full run, a model that is already trained is reused (training takes a long time).
    Delete the .pt file to train it again. In quick mode we always train."""
    if QUICK or not (OUT / model_file).exists():
        return True
    print(f"\n>>> {model_file} already exists, skipping training")
    return False


# %% [markdown]
# ---
# ## 0. Sanity checks
# Small tests: are the random rotations real rotations, and is the Fokker-Planck
# residual zero for a model where we know the exact answer?

# %%
run("test_ms2.py")

# %% [markdown]
# ---
# ## 1. Toy system: train with and without Fokker-Planck regularization
# Both models are the MLP from Milestone 1. `alpha` is the weight of the Fokker-Planck term:
# alpha = 0 means normal training (denoising score matching only).

# %%
toy_epochs = 3 if QUICK else 180

if needs_training("mb_dsm.pt"):
    run("run_fp_toy.py", "--alpha", 0, "--epochs", toy_epochs, "--out", OUT / "mb_dsm.pt")
if needs_training("mb_fp.pt"):
    run("run_fp_toy.py", "--alpha", 5e-4, "--epochs", toy_epochs, "--out", OUT / "mb_fp.pt")

# %% [markdown]
# ---
# ## 2. Toy system: compare the Fokker-Planck error of the two models
# Prints a table: the Fokker-Planck error at several diffusion times t.
# Lower is better (0 = the model fulfils the Fokker-Planck equation exactly).

# %%
run("run_fp_toy.py", "--compare", OUT / "mb_dsm.pt", OUT / "mb_fp.pt")

# %% [markdown]
# ---
# ## 3. Toy system: simulation with the learned forces
# Runs a Langevin simulation with the true force and with the force of each model,
# and also draws samples directly from each diffusion model.
# Prints the PMF and JS errors and saves the density plots in mb_simulation.png.

# %%
if QUICK:
    simulation_settings = ["--n-steps", 3000, "--burn-in", 500, "--n-iid", 5000]
else:
    simulation_settings = []   # use the default settings of simulate_toy.py

run("simulate_toy.py",
    "--models", OUT / "mb_dsm.pt", OUT / "mb_fp.pt",
    "--names", "no FP", "FP",
    "--out", OUT / "mb_simulation.png",
    *simulation_settings)

# %% [markdown]
# ---
# ## 4. Alanine Dipeptide: train the graph transformer
# Two models: one sees every training molecule in a random orientation (random rotations),
# the other one does not. This lets us check if the rotations make the model equivariant.
# Needs the Alanine Dipeptide data (downloaded on the first run of Milestone 1).
# A full training run takes about 1.5 hours per model.

# %%
if QUICK:
    aldp_settings = ["--n-train", 2000, "--epochs", 2, "--n-gen", 200, "--sample-steps", 50]
else:
    aldp_settings = []   # use the default settings of train_aldp.py

if needs_training("aldp_rot.pt"):
    run("train_aldp.py", "--out", OUT / "aldp_rot.pt", *aldp_settings)
if needs_training("aldp_norot.pt"):
    run("train_aldp.py", "--no-rotation", "--out", OUT / "aldp_norot.pt", *aldp_settings)

# %% [markdown]
# ---
# ## 5. Alanine Dipeptide: results
# Saves the training curves (aldp_loss.png) and the Ramachandran plots (aldp_ramachandran.png),
# and prints the JS / PMF errors and the equivariance error of both models.
# It also checks the generated molecules:
#   - chirality: the fraction of molecules with the same handedness as the data
#     (1.0 = all correct, 0.5 = random)
#   - bond lengths: how far the bonds are from the average bond length in the data

# %%
analysis_settings = ["--n-ref", 5000] if QUICK else []

run("analyze_aldp.py",
    "--models", OUT / "aldp_rot.pt", OUT / "aldp_norot.pt",
    "--names", "with rotations", "without rotations",
    *analysis_settings)

print(f"\nDone. All results are in {OUT}")
