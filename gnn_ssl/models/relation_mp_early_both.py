"""R1 early with both orders of every pair in the microphone averages (0e, pair-order test).

R1 early (relation_mp_early.py) encodes every pair once, in the order i < j, so a microphone's average mixes
pairs in which it comes first with pairs in which it comes second, depending on the microphone numbering.
MPNN-GCC and its no-GCN control encode both orders (graph_rel_net.Edge2Node). Here R1 early does the same:

    R1 early        h_i = mean_j E(x_ij),  x_ij always in the order i < j
    R1 early both   h_i = mean_j (E(x_ij) + E(x_ji)) / 2

x_ji: the pair as seen from j (GCC lag axis and coordinates swapped). F still gets the raw pair in the order
i < j. Same parameters and initial weights as R1 early; h no longer depends on the microphone numbering.
"""

import torch

from .relation_mp_early import ContextPairwiseRelationNetwork, R1EarlyNet


class BothOrdersPairwiseRelationNetwork(ContextPairwiseRelationNetwork):
    def encode(self, x, pairs):
        n_mics = x[self.signal_key].shape[1]
        swapped = torch.stack([self.on_start_hook(x, j, i)
                               for i in range(n_mics) for j in range(i + 1, n_mics)], dim=1)
        return 0.5 * (self.encoder(pairs) + self.encoder(swapped))


class R1EarlyBothNet(R1EarlyNet):
    relation_network_class = BothOrdersPairwiseRelationNetwork
