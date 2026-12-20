# Project-Machine-Learning

Energy-based diffusion models for molecular sampling and simulation
(Plainer et al., NeurIPS 2025, arXiv:2506.17139).

| Folder | Content |
|---|---|
| [`MS1/`](MS1/) | **Milestone 1: Data and Prototype**, the submitted code. See [`MS1/README.md`](MS1/README.md) for how to run it. |
| [`MS2/`](MS2/) | **Milestone 2**: Fokker–Planck regularization, graph transformer, rotations. See [`MS2/README.md`](MS2/README.md) for how to run it. |
| `Learning/` | Personal learning notebooks (not part of the submission) |
| `report/` | Report figures |

Quick start:

```bash
cd MS1
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python exe.py
```
