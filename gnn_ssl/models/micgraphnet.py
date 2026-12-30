"""MicGraphNet, adapted: pairs and microphones update each other in turn (full graph-network block).

Jeong et al., "MicGraphNet: Microphone Graph Network for Cross-Correlation-Based Time Delay Estimation",
SSRN preprint 5280859 (Measurement 258, 2026; docs/LITERATURE.md §11). No public code; written from §3 and
Fig. 4 of the preprint.

    e_ij = Lin(x_ij),  v_i = Lin(p_i)                      (node = microphone coordinates)
    repeat 6 times:   e'_ij = phi_e(e_ij, v_i, v_j)        (edge block, both directions of every pair)
                      v'_i  = phi_v(v_i, mean_j e'_ij)     (node block)
                      e <- e + e',  v <- v + v'            (residual)
    y = G(mean over the ordered pairs of e_ij)

phi_e, phi_v: two dense layers of 128, each with batch normalisation and tanh.

Adapted to our task: mean instead of concatenation over a microphone's pairs (theirs has exactly 4
microphones); edge = GNN-SSL's pair features (theirs: cross-correlation); readout = average over both
directions, as theirs, then GNN-SSL's mean over pairs and G (theirs: one time delay per pair, then least
squares); no microphone-position noise in training (our positions are exact). Not in the preprint, chosen
here: the linear input projections (the residual needs width 128 from the first round) and one residual
per round (Fig. 4a). The node block of the last round is left out: the readout uses only the pairs, so it
could not change the output.
"""

import torch
import torch.nn as nn

from .base.mlp import MLP
from .directed_pairs import DirectedPairFeatures, pair_states
from .gnn_ssl import GnnSslNet


class DenseUpdate(nn.Module):
    """phi: 2 x (linear, batch normalisation, tanh) on the last dimension."""

    def __init__(self, n_input, dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_input, dim), nn.BatchNorm1d(dim), nn.Tanh(),
            nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.Tanh(),
        )

    def forward(self, x):
        return self.layers(x.flatten(end_dim=-2)).reshape(*x.shape[:-1], -1)


class MicGraphNetwork(nn.Module):
    """x -> updated embedding of every ordered pair, (batch, n_mics * (n_mics - 1), dim)."""

    def __init__(self, pair_features, n_edge, dim, n_rounds):
        super().__init__()
        self.pair_features = pair_features
        self.edge_projection = nn.Linear(n_edge, dim)
        self.node_projection = nn.Linear(3, dim)
        self.edge_updates = nn.ModuleList(DenseUpdate(3 * dim, dim) for _ in range(n_rounds))
        self.node_updates = nn.ModuleList(DenseUpdate(2 * dim, dim) for _ in range(n_rounds - 1))

    def forward(self, x):
        edges, mics = self.pair_features(x)
        e, v = self.edge_projection(edges), self.node_projection(mics)
        for i, edge_update in enumerate(self.edge_updates):
            new_e = edge_update(torch.cat([e, *pair_states(v)], dim=-1))
            if i < len(self.node_updates):
                v = v + self.node_updates[i](torch.cat([v, new_e.mean(dim=2)], dim=-1))
            e = e + new_e
        return e.flatten(start_dim=1, end_dim=2)


class PairReadout(nn.Module):
    """Mean over the ordered pairs, then GNN-SSL's G with input size dim (hidden size unchanged)."""

    def __init__(self, dim, hidden, n_output, n_layers, activation):
        super().__init__()
        self.relation_fusion_network = MLP(dim, n_output, hidden, n_layers, activation, None)

    def forward(self, pairs):
        return self.relation_fusion_network(pairs.mean(dim=1))


class MicGraphNet(GnnSslNet):
    """GnnSslNet's inputs and grid output around the network above, which replaces F."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        c, dim = self.config, int(self.config["mp_dim"])
        n_edge = self.pairwise_relation_network.on_start_hook.n_output
        self.pairwise_relation_network = MicGraphNetwork(
            DirectedPairFeatures(c), n_edge, dim, int(c["mp_layers"]))
        self.relation_fusion_network = PairReadout(
            dim, self.n_pairwise_features, self.n_output_features, c["n_layers"], c["activation"])
