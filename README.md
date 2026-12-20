# Project-Machine-Learning

Energy-based diffusion models for molecular sampling and simulation
(Plainer et al., NeurIPS 2025, arXiv:2506.17139).

| Folder | Content |
|---|---|
| [`MS1/`](MS1/) | **Milestone 1: Data and Prototype**, the submitted code. See [`MS1/README.md`](MS1/README.md) for how to run it. |
| [`MS2/`](MS2/) | **Milestone 2**: Fokker–Planck regularization, graph transformer, rotations. See [`MS2/README.md`](MS2/README.md) for how to run it. |
| `Learning/` | Personal learning notebooks (not part of the submission) |

## Quick start

Both milestones use the same Python environment (Python 3.10 or 3.11), which is created in `MS1/`.

**Milestone 1**

```bash
cd MS1
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python exe.py
```

**Milestone 2** (the Alanine Dipeptide data is downloaded to `~/pml-data/` on the first run)

```bash
source MS1/.venv/bin/activate   # the environment from Milestone 1 (create it as above)
cd MS2
python exe.py --quick           # short test run (a few minutes), results go to MS2/quick_run/
python exe.py                   # full run, reuses the trained models in MS2/
```
