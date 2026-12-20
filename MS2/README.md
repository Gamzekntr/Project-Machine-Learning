# Milestone 2

Machine Learning Project, based on *Consistent Sampling and Simulation: Molecular Dynamics with
Energy-Based Diffusion Models* (Plainer, Wu, Klein, Günnemann, Noé, NeurIPS 2025, arXiv:2506.17139).

In this milestone we build on the prototype from Milestone 1:

1. **Fokker–Planck regularization** on the Müller–Brown toy system: we train the model with and
   without the extra Fokker–Planck term and check whether simulation with the learned force
   agrees with sampling from the diffusion model.
2. **A graph transformer for Alanine Dipeptide**: a larger model that works on the 22 atoms of the molecule.
3. **Rotations and equivariance**: we train with and without random rotations of the training
   molecules and measure how much the model's output depends on the molecule's orientation.
4. **Checking the generated molecules**: do they have the right handedness (chirality), and are
   their bond lengths close to those in the data?

`exe.py` is the main executable. It runs all steps from start to finish.

---

## Installation

MS2 uses the code and the Python environment of Milestone 1. Install it as described in
[`../MS1/README.md`](../MS1/README.md):

```bash
cd MS1
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The Alanine Dipeptide data is downloaded on the first run (of Milestone 1 or 2) and stored in
`~/pml-data/` (or in the folder set by `PML_DATA`).

---

## How to run

From the repository root:

```bash
source MS1/.venv/bin/activate   # the environment from Milestone 1
cd MS2
python exe.py --quick           # short test run, a few minutes
python exe.py                   # full run
```

- **`--quick`** only checks that everything works. It uses tiny settings, so its numbers mean nothing.
  Its results go to `MS2/quick_run/`.
- **The full run** saves its results in `MS2/`. Training takes a long time (the Alanine Dipeptide
  models take about 1.5 hours each). If a trained model (`.pt` file) is already there, it is reused
  and not trained again. Delete the file to train it again.
- **The trained models are included** (`mb_dsm.pt`, `mb_fp.pt`, `aldp_rot.pt`, `aldp_norot.pt`),
  so the full run skips training and only runs the sanity checks, the comparison, the simulation
  and the analysis.

`exe.py` can also be opened in VS Code or Jupyter and run cell by cell.

### What `exe.py` does

| Step | What happens | Output |
|---|---|---|
| 0. Sanity checks | tests for the rotation and Fokker–Planck code | "ok" per test |
| 1. Toy training | trains the Milestone 1 model on Müller–Brown, once without and once with Fokker–Planck regularization | `mb_dsm.pt`, `mb_fp.pt` |
| 2. Toy comparison | Fokker–Planck error of both models (lower is better) | table |
| 3. Toy simulation | simulates with the true force and with each learned force; compares with samples drawn directly from the models | table, `mb_simulation.png` |
| 4. Alanine Dipeptide training | trains the graph transformer with and without random rotations | `aldp_rot.pt`, `aldp_norot.pt` |
| 5. Alanine Dipeptide results | training curves, Ramachandran plots, errors and equivariance of both models; chirality and bond lengths of the generated molecules | tables, `aldp_loss.png`, `aldp_ramachandran.png` |

Each step starts one script from this folder. You can also run the scripts on their own; the
exact commands are at the top of each file.

---

## Folder structure

```
MS2/
├── exe.py                 # main executable: runs all steps
│
├── run_fp_toy.py          # step 1 + 2: toy training with / without Fokker–Planck, comparison
├── simulate_toy.py        # step 3: simulation with the learned forces
├── train_aldp.py          # step 4: Alanine Dipeptide training
├── analyze_aldp.py        # step 5: Alanine Dipeptide results (incl. chirality, bond lengths)
├── test_ms2.py            # step 0: sanity checks
│
├── fokker_planck.py       # Fokker–Planck error and training loop
├── graph_transformer.py   # the graph transformer model
├── rotations.py           # random rotations and the equivariance error
├── data.py, model.py, langevin.py, mueller_brown.py, metrics.py, viz.py   # from Milestone 1
│
├── mb_dsm.pt, mb_fp.pt    # trained toy models (without / with Fokker–Planck)
├── aldp_rot.pt, aldp_norot.pt   # trained graph transformers (with / without rotations)
├── mb_simulation.png, aldp_loss.png, aldp_ramachandran.png   # result figures
│
└── data/                  # Müller–Brown training samples
```

`dihedrals.py` is imported from `../MS1/`, so keep both folders next to each other.

---

## References

- Plainer et al., *Consistent Sampling and Simulation: Molecular Dynamics with Energy-Based Diffusion Models*, NeurIPS 2025. Code: https://github.com/noegroup/ScoreMD
- Müller & Brown, *Theoretica Chimica Acta* 53, 1979
