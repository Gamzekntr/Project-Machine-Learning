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


class MultiHeadSelfAttention(nn.Module):
    """Every atom looks at every other atom and collects information from them.

    For one head:
        q_i = W_q h_i,  k_j = W_k h_j,  v_j = W_v h_j
        weight_ij = softmax_j( q_i . k_j / sqrt(head_dim) )
        out_i     = sum_j weight_ij * v_j
    With several heads, each head does this on its own slice of the features,
    so different heads can focus on different things.
    """

    def __init__(self, hidden_dim, n_heads):
        super().__init__()
        if hidden_dim % n_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, hidden_dim)

    def split_heads(self, x):
        # (N, n_atoms, hidden_dim) -> (N, n_heads, n_atoms, head_dim)
        N, n_atoms, _ = x.shape
        return x.reshape(N, n_atoms, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, h):
        N, n_atoms, hidden_dim = h.shape
        q = self.split_heads(self.query(h))
        k = self.split_heads(self.key(h))
        v = self.split_heads(self.value(h))

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)   # (N, n_heads, n_atoms, n_atoms)
        weights = torch.softmax(scores, dim=-1)                         # each row sums to 1
        out = weights @ v                                               # (N, n_heads, n_atoms, head_dim)

        # Put the heads back together: -> (N, n_atoms, hidden_dim)
        out = out.transpose(1, 2).reshape(N, n_atoms, hidden_dim)
        return self.output(out)


class TransformerBlock(nn.Module):
    """One layer: self-attention, then an MLP applied to each atom separately.

    Both parts use a residual connection (h = h + ...) and LayerNorm, which
    keeps training stable when we stack several blocks.
    We use SiLU instead of ReLU because the model must be smooth: the score is a
    derivative of the energy, and training differentiates the score once more.
    """

    def __init__(self, hidden_dim, n_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attention = MultiHeadSelfAttention(hidden_dim, n_heads)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.SiLU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )

    def forward(self, h):
        h = h + self.attention(self.norm1(h))   # atoms exchange information
        h = h + self.mlp(self.norm2(h))         # each atom updates its own features
        return h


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

        # n_layers transformer blocks, applied one after another.
        self.blocks = nn.ModuleList([TransformerBlock(hidden_dim, n_heads) for _ in range(n_layers)])
