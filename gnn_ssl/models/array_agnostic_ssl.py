"""Zaid et al. 2026, adapted: message passing whose messages read the pair features, then a Transformer.

Zaid, Kujawski & Sarradj, "Towards Microphone Array Geometry Agnostic Sound Source Characterization: A
Message Passing Neural Network Approach", Forum Acusticum 2026 (docs/LITERATURE.md §11). Written from
the paper and the authors' code (siavashzaid/array-agnostic-ssl, e62c1ed, BSD-3); where the paper is
less specific the code decides, because only the code's layers give the paper's 550 k parameters.

    h_i = LayerNorm(ReLU(Lin(p_i)))                                (node = microphone coordinates)
    h_i <- h_i + MLP2(h_i, mean_j MLP1(h_i, h_j, x_ij))            (Eq. 7; 4 layers, D = 64)
    t_i = Lin(h_i);  t = Transformer(t)                            (6 pre-norm layers, 8 heads, over the mics)
    y = MLP(mean_i t_i)                                            (hidden 256, GELU)

MLP1 and MLP2: linear, ReLU, dropout, linear. No relation network: pairs only enter through the
messages, and the output is read from the microphones. model.attention_layers: 0 removes the
Transformer and nothing else (a node-based GNN without a relation readout).

Adapted to our task: node input = 3-D coordinates (theirs: auto-power and polar position in a compact
planar array); edge = GNN-SSL's pair features x_ij (theirs: distance and cross-spectrum at one
frequency); output = the 25x25 grid (theirs: position and strength); trained with our recipe (theirs:
AdamW with weight decay, gradient clipping, MSE).
"""

import torch
import torch.nn as nn

from .directed_pairs import DirectedPairFeatures, pair_states
from .gnn_ssl import GnnSslNet


def two_layer_mlp(n_input, dim, dropout):
    return nn.Sequential(nn.Linear(n_input, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, dim))


class EdgeConditionedLayer(nn.Module):
    """h_i <- h_i + MLP2(h_i, mean_j MLP1(h_i, h_j, x_ij))"""

    def __init__(self, dim, n_edge, dropout):
        super().__init__()
        self.message = two_layer_mlp(2 * dim + n_edge, dim, dropout)
        self.update = two_layer_mlp(2 * dim, dim, dropout)

    def forward(self, h, edges):
        messages = self.message(torch.cat([*pair_states(h), edges], dim=-1)).mean(dim=2)
        return h + self.update(torch.cat([h, messages], dim=-1))


class ArrayAgnosticSslGraphNetwork(nn.Module):
    """x -> one token per microphone, (batch, n_mics, dim)."""

    def __init__(self, pair_features, n_edge, dim, n_layers, n_attention_layers, n_heads, dropout):
        super().__init__()
        self.pair_features = pair_features
        self.node_encoder = nn.Sequential(nn.Linear(3, dim), nn.ReLU(), nn.LayerNorm(dim))
        self.layers = nn.ModuleList(EdgeConditionedLayer(dim, n_edge, dropout) for _ in range(n_layers))
        self.token_projection = nn.Linear(dim, dim)
        self.transformer = nn.Identity()
        if n_attention_layers > 0:
            layer = nn.TransformerEncoderLayer(dim, n_heads, 4 * dim, dropout, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.transformer = nn.TransformerEncoder(layer, n_attention_layers)

    def forward(self, x):
        edges, mics = self.pair_features(x)
        h = self.node_encoder(mics)
        for layer in self.layers:
            h = layer(h, edges)
        return self.transformer(self.token_projection(h))


class NodeReadout(nn.Module):
    """Mean over the microphones, then the authors' prediction MLP with the grid as output."""

    def __init__(self, dim, hidden, n_output, dropout):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_output),
        )

    def forward(self, tokens):
        return self.head(tokens.mean(dim=1))


class ArrayAgnosticSslNet(GnnSslNet):
    """GnnSslNet's inputs and grid output around the network above, which replaces F and G."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        c = self.config
        dim, dropout = int(c["mp_dim"]), float(c["dropout_rate"])
        n_edge = self.pairwise_relation_network.on_start_hook.n_output
        self.pairwise_relation_network = ArrayAgnosticSslGraphNetwork(
            DirectedPairFeatures(c), n_edge, dim, int(c["mp_layers"]),
            int(c["attention_layers"]), int(c["attention_heads"]), dropout,
        )
        self.relation_fusion_network = NodeReadout(dim, int(c["head_dim"]), self.n_output_features, dropout)
