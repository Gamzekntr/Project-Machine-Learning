"""Graph transformer energy model for molecules (Plainer et al. 2025, Section 3.2).

It replaces the MLP from Milestone 1 (model.Model) and keeps the same interface:
    model.energy(X, t)   X: (N, n_atoms, 3)  ->  E_theta(x, t), shape (N,)
    model(X, t)          score s_theta = -grad_x E_theta, shape (N, n_atoms, 3)

The molecule is treated as a fully connected graph: every atom is a token,
and self-attention lets every atom look at every other atom.
"""
import math

import torch
import torch.nn as nn


def atom_types_from_elements(elements):
    """Turn element symbols like ['H', 'C', 'C', 'O', ...] into integer ids.

    Returns (atom_types, n_atom_types). Example: ['H', 'C', 'H'] -> [1, 0, 1], 2
    """
    names = sorted(set(elements))                       # e.g. ['C', 'H', 'N', 'O']
    ids = [names.index(e) for e in elements]
    return torch.tensor(ids, dtype=torch.long), len(names)


class TimeEmbedding(nn.Module):
    """Turns the diffusion time t (a number in [0, 1]) into a vector of size hidden_dim.

    A single number is hard for a network to use, so we first write it as
    sin(w * t) and cos(w * t) for several frequencies w (slow and fast waves),
    then pass this through a small MLP.
    """

    def __init__(self, hidden_dim, n_frequencies=16):
        super().__init__()
        # Fixed (not learned) frequencies from 1 to 100, spaced on a log scale.
        frequencies = torch.exp(torch.linspace(0.0, math.log(100.0), n_frequencies))
        self.register_buffer("frequencies", frequencies)
        self.mlp = nn.Sequential(
            nn.Linear(2 * n_frequencies, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t):
        # t: (N,)  ->  angles: (N, n_frequencies)
        angles = t[:, None] * self.frequencies[None, :]
        features = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.mlp(features)                        # (N, hidden_dim)


class GraphTransformer(nn.Module):
    """Energy-based model E_theta(x, t) built from a graph transformer.

    n_atom_types: number of different atom types (size of the embedding table)
    hidden_dim:   size of the feature vector of each atom
    n_heads:      number of attention heads (hidden_dim must be divisible by it)
    n_layers:     number of transformer blocks
    atom_types:   integer type of every atom in the molecule, shape (n_atoms,)
    """

    def __init__(self, n_atom_types, hidden_dim=128, n_heads=4, n_layers=3, atom_types=None):
        super().__init__()
        if atom_types is None:
            raise ValueError("atom_types is required, e.g. from atom_types_from_elements(...)")
        atom_types = torch.as_tensor(atom_types, dtype=torch.long)
        # A buffer is saved with the model and moved by .to(device), but is not trained.
        self.register_buffer("atom_types", atom_types)
        self.n_atoms = len(atom_types)

        # Each atom type gets its own learned vector of size hidden_dim.
        self.atom_embedding = nn.Embedding(n_atom_types, hidden_dim)
        # The diffusion time t also becomes a vector of size hidden_dim.
        self.time_embedding = TimeEmbedding(hidden_dim)
