"""R2 with several message-passing rounds (0e wave 2), and R3, a plain GCN control.

R2 (relation_mp.py) does one round of messages computed from each pair's embedding. Here the same round
is repeated model.mp_rounds times with the same weights, so depth is the only change and the parameter
count stays R2's:

    h_i^0 = Lin(p_i);   h_i^l = h_i^(l-1) + mean_j phi(h_i^(l-1), h_j^(l-1), P e_ij),   l = 1 .. L

R3 replaces F by a stock GCN on the microphones (uniform weights, complete graph):

    h_i = mean_j x_ij  (raw pair features as seen from mic i, incl. coordinates and room size)
    h <- ReLU(GCN1(h)),  h <- ReLU(GCN2(h)),  y = G(mean_i h_i)

With uniform weights on a complete graph every row of the normalised adjacency is 1/M, so all microphones
get the same state and R3 sees only the average of the raw pair features over all pairs: a lower bound
for what exchange without pair-specific processing can do, not a candidate.
"""

import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv

from ..feature_extractors.graph_features import _build_complete_directed_edge_index
from .directed_pairs import DirectedPairFeatures
from .gnn_ssl import SIGNAL_KEY, GnnSslNet
from .relation_mp import ContentMessagePassing, R2Net, pair_incidence


class RepeatedContentMessagePassing(ContentMessagePassing):
    """R2's round, n_rounds times with shared weights (1 = R2)."""

    n_rounds = 1

    def forward(self, pairs, mics):
        n_mics = mics.shape[1]
        first, second = pair_incidence(n_mics, pairs)
        e = self.pair_projection(pairs)
        h = self.node_init(mics)
        for _ in range(self.n_rounds):
            h_i, h_j = first.T @ h, second.T @ h
            to_i = self.message(torch.cat([h_i, h_j, e], dim=-1))   # receiver first
            to_j = self.message(torch.cat([h_j, h_i, e], dim=-1))
            h = h + (first @ to_i + second @ to_j) / (n_mics - 1)
        return e, first.T @ h, second.T @ h


class R2RoundsNet(R2Net):
    message_passing_class = RepeatedContentMessagePassing

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.relation_fusion_network.message_passing.n_rounds = int(self.config["mp_rounds"])


class NodeGcn(nn.Module):
    """Takes F's place: x -> x with x["signal"] = microphone states (batch, n_mics, n_output)."""

    def __init__(self, config, n_input, n_output, activation):
        super().__init__()
        self.pair_features = DirectedPairFeatures(config)
        self.gcn1 = GCNConv(n_input, n_output)
        self.gcn2 = GCNConv(n_output, n_output)
        self.activation = activation()

    def forward(self, x):
        edges, mics = self.pair_features(x)
        graph = _build_complete_directed_edge_index(mics.shape[1], mics.device)
        h = edges.mean(dim=2)
        h = self.activation(self.gcn1(h, graph))
        x[SIGNAL_KEY] = self.activation(self.gcn2(h, graph))
        return x


class R3Net(GnnSslNet):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        n_input = self.pairwise_relation_network.on_start_hook.n_output
        self.pairwise_relation_network = NodeGcn(self.config, n_input, self.n_pairwise_features, self.activation)
