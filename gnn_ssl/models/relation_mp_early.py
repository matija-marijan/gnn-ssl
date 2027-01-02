"""R1 with the exchange before F instead of after it (0e wave 2, placement test).

R1 (relation_mp.py) lets F process every pair on its own, then updates each pair with its two microphones'
averages. MPNN-GCC gives F the averages together with the raw pair. Here R1 does the same:

    R1        e_ij = F(x_ij);  h_i = mean_j e_ij;     e'_ij = e_ij + F2(P1 e_ij, P2 h_i, P2 h_j)
    R1 early  h_i = mean_j E(x_ij);                   e_ij = F(x_ij, h_i, h_j)
    both      y = G(mean over pairs)

E: 3 linear + ReLU layers, n_x -> d -> d -> d, d = model.mp_dim: the size of MPNN's edge encoder, without its
LayerNorms and relative geometry. Pairs i < j, as R1. With F's weights for h at 0 this is GNN-SSL exactly.
"""

import torch
import torch.nn as nn

from .base.base_relation_network import PairwiseRelationNetwork
from .base.mlp import MLP
from .gnn_ssl import SIGNAL_KEY, GnnSslNet
from .relation_mp import pair_incidence


class ContextHook(nn.Module):
    """The wrapped pair hook; n_output also counts the two microphone states F gets."""

    def __init__(self, hook, dim):
        super().__init__()
        self.hook = hook
        self.n_output = hook.n_output + 2 * dim

    def forward(self, x, i, j):
        return self.hook(x, i, j)


class ContextPairwiseRelationNetwork(PairwiseRelationNetwork):
    """F on [x_ij | h_i | h_j], h_i = mean over mic i's pairs of their encoding."""

    def __init__(self, hook, encoder, dim, n_output, **kwargs):
        super().__init__(None, n_output, ContextHook(hook, dim), **kwargs)
        self.encoder = encoder

    def encode(self, x, pairs):
        """What the microphones average; relation_mp_early_both.py changes only this."""
        return self.encoder(pairs)

    def forward(self, x):
        n_mics = x[self.signal_key].shape[1]
        pairs = torch.stack([self.on_start_hook(x, i, j)
                             for i in range(n_mics) for j in range(i + 1, n_mics)], dim=1)
        first, second = pair_incidence(n_mics, pairs)
        h = (first + second) @ self.encode(x, pairs) / (n_mics - 1)   # (batch, n_mics, dim)
        x[self.signal_key] = self.pairwise_relation_network(
            torch.cat([pairs, first.T @ h, second.T @ h], dim=-1))
        return x


class R1EarlyNet(GnnSslNet):
    relation_network_class = ContextPairwiseRelationNetwork

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        c, dim = self.config, int(self.config["mp_dim"])
        hook = self.pairwise_relation_network.on_start_hook
        self.pairwise_relation_network = self.relation_network_class(
            hook, MLP(hook.n_output, dim, dim, 3, c["activation"], c["activation"]), dim, self.n_pairwise_features,
            activation=c["activation"], output_activation=None, init_layers=c["init_layers"],
            batch_norm=c["batch_norm"], dropout_rate=c["dropout_rate"], n_layers=c["n_layers"], signal_key=SIGNAL_KEY,
        )
