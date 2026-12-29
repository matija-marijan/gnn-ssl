"""R1 and R2: GNN-SSL with one round of message passing between F and G.

e_ij = F(x_ij) for every pair i < j, as in GNN-SSL; then each microphone i collects a state h_i
from its pairs, and each pair is updated with the states of its two microphones:

    R1   h_i = mean_j e_ij                                       (plain average, no parameters)
         e'_ij = e_ij + F2(P1 e_ij, P2 h_i, P2 h_j)
    R2   h_i0 = Lin(p_i);  h_i = h_i0 + mean_j phi(h_i0, h_j0, P e_ij)   (messages from the pair's content)
         e'_ij = e_ij + F2(P e_ij, h_i, h_j)
    both y = G(mean over pairs of e'_ij)

F, G, the inputs and the grid output are GnnSslNet's; no relative geometry, LayerNorm or distance
weights. P1, P2, P: linear + ReLU, 625 -> d. phi: 3d -> d -> d, ReLU after both layers (as F).
F2: 3d -> d -> 625, linear output. d = model.mp_dim; 128 keeps the 0e parameter cap (<= parent + 15 %).

model.skip_connection: true (default configs) keeps e_ij and adds the update to it, so F2 = 0 gives
GNN-SSL back. false = "raw": e'_ij = F2(...), where all pair information passes d numbers; meant as
a later ablation (user, DECISIONS 2026-12-29 "queue 2 plan").
"""

import torch
import torch.nn as nn

from .base.mlp import MLP, fc_block
from .gnn_ssl import SIGNAL_KEY, GnnSslNet


def pair_incidence(n_mics, like):
    """first, second: (n_mics, n_pairs) one-hot matrices of i and j for the pairs i < j, in F's order."""
    i, j = torch.triu_indices(n_mics, n_mics, offset=1, device=like.device)
    one_hot = torch.eye(n_mics, device=like.device, dtype=like.dtype)
    return one_hot[:, i], one_hot[:, j]


class PlainMessagePassing(nn.Module):
    """R1: a microphone's state is the mean embedding of its pairs."""

    def __init__(self, n_pair, dim, activation):
        super().__init__()
        self.pair_projection = fc_block(n_pair, dim, activation)
        self.node_projection = fc_block(n_pair, dim, activation)

    def forward(self, pairs, mics):
        n_mics = mics.shape[1]
        first, second = pair_incidence(n_mics, pairs)
        h = (first + second) @ pairs / (n_mics - 1)   # (batch, n_mics, n_pair)
        h = self.node_projection(h)
        return self.pair_projection(pairs), first.T @ h, second.T @ h


class ContentMessagePassing(nn.Module):
    """R2: messages computed from both microphones' states and the embedding of the pair between them."""

    def __init__(self, n_pair, dim, activation):
        super().__init__()
        self.pair_projection = fc_block(n_pair, dim, activation)
        self.node_init = nn.Linear(3, dim)
        self.message = nn.Sequential(fc_block(3 * dim, dim, activation), fc_block(dim, dim, activation))

    def forward(self, pairs, mics):
        n_mics = mics.shape[1]
        first, second = pair_incidence(n_mics, pairs)
        e = self.pair_projection(pairs)
        h = self.node_init(mics)
        h_i, h_j = first.T @ h, second.T @ h   # (batch, n_pairs, dim)
        to_i = self.message(torch.cat([h_i, h_j, e], dim=-1))   # receiver first
        to_j = self.message(torch.cat([h_j, h_i, e], dim=-1))
        h = h + (first @ to_i + second @ to_j) / (n_mics - 1)
        return e, first.T @ h, second.T @ h


class MessagePassingFusion(nn.Module):
    """Pair update (message passing + F2), then the parent's RelationFusionNetwork (mean over pairs, G)."""

    def __init__(self, message_passing, pair_update, relation_fusion_network, skip_connection):
        super().__init__()
        self.message_passing = message_passing
        self.pair_update = pair_update
        self.relation_fusion_network = relation_fusion_network
        self.skip_connection = skip_connection

    def forward(self, x):
        pairs = x[SIGNAL_KEY]   # (batch, n_pairs, n_pairwise_features)
        mics = x["metadata"]["local"]["mic_coordinates"][..., :3]
        update = self.pair_update(torch.cat(self.message_passing(pairs, mics), dim=-1))
        x[SIGNAL_KEY] = pairs + update if self.skip_connection else update
        return self.relation_fusion_network(x)


class RelationMessagePassingNet(GnnSslNet):
    """Base of R1 and R2; the subclass names the message passing."""

    message_passing_class = None

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        dim, n_pair = int(self.config["mp_dim"]), self.n_pairwise_features
        activation = self.activation
        self.relation_fusion_network = MessagePassingFusion(
            self.message_passing_class(n_pair, dim, activation),
            MLP(3 * dim, n_pair, dim, 2, self.config["activation"], None),
            self.relation_fusion_network,
            bool(self.config["skip_connection"]),
        )


class R1Net(RelationMessagePassingNet):
    message_passing_class = PlainMessagePassing


class R2Net(RelationMessagePassingNet):
    message_passing_class = ContentMessagePassing
