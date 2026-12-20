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
    beta_min, beta_max: VP-SDE noise schedule, same as in model.Model
    """

    def __init__(self, n_atom_types, hidden_dim=128, n_heads=4, n_layers=3, atom_types=None,
                 beta_min=0.1, beta_max=20.0):
        super().__init__()
        self.beta_min, self.beta_max = beta_min, beta_max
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

        # Turns the (x, y, z) position of each atom into a vector of size hidden_dim.
        self.position_layer = nn.Linear(3, hidden_dim)

        # After the blocks, each atom's features become one number: its energy.
        self.energy_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            # No bias: a constant added to the energy does not change the score
            # (its gradient is zero), so the bias could never be learned.
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def energy(self, X, t):
        """E_theta(x, t), shape (N,). X: (N, n_atoms, 3), t: a number or shape (N,)."""
        N = X.shape[0]
        t = torch.as_tensor(t, dtype=X.dtype, device=X.device).expand(N)

        # 1) Center the molecule: subtract its mean position.
        #    Then moving the whole molecule does not change the energy.
        x = X - X.mean(dim=1, keepdim=True)                     # (N, n_atoms, 3)

        # 2) Build the input features of every atom by adding three vectors:
        #    what the atom is, where it is, and the diffusion time.
        h_atom = self.atom_embedding(self.atom_types)           # (n_atoms, hidden_dim)
        h_pos = self.position_layer(x)                          # (N, n_atoms, hidden_dim)
        h_time = self.time_embedding(t)                         # (N, hidden_dim)
        h = h_pos + h_atom[None, :, :] + h_time[:, None, :]     # (N, n_atoms, hidden_dim)

        # 3) Let the atoms exchange information through the transformer blocks.
        for block in self.blocks:
            h = block(h)

        # 4) One energy per atom, then add them up to get the energy of the molecule.
        atom_energies = self.energy_head(h).squeeze(-1)         # (N, n_atoms)
        return atom_energies.sum(dim=1)                         # (N,)

    def forward(self, X, t, create_graph=True):
        """Score s_theta(x, t) = -grad_x E_theta(x, t), shape (N, n_atoms, 3).

        create_graph=True keeps the graph of the gradient, so the training loss
        (which uses the score) can be differentiated w.r.t. the weights.
        Use create_graph=False for sampling / simulation, which is faster.
        """
        with torch.enable_grad():   # we need gradients even inside torch.no_grad()
            x = X if X.requires_grad else X.detach().requires_grad_(True)
            grad, = torch.autograd.grad(self.energy(x, t).sum(), x, create_graph=create_graph)
        return -grad

    # VP-SDE noise schedule, same as model.Model, so the losses in
    # fokker_planck.py work with this model without changes.
    def beta(self, t):
        return self.beta_min + t * (self.beta_max - self.beta_min)

    def marginal(self, t):
        ib = self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * t ** 2
        return torch.exp(-0.5 * ib), torch.sqrt(1 - torch.exp(-ib))
