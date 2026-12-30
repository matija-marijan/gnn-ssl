"""Controls for MPNN-GCC: which part of its message-passing branch gives the gain over GNN-GCC on hrand?

MPNN_GCC adds one branch to GNN-GCC: an edge encoder, then a per-mic average of the encoded pairs
(Edge2Node), then 2 GCN layers. F gets the resulting h_i and h_j next to the raw pair features. Queue 2
showed that this branch gives the gain, not that the exchange between microphones does (DECISIONS
2026-12-30 "queue 2 analysed").

    MpnnNoExchangeNet   the same layers and parameters, but nothing is averaged over pairs or mics:
                        F gets z_ij and z_ji, each computed from its own directed pair only
    MpnnNoGcnNet        without the 2 GCN layers and their LayerNorms: h_i is the per-mic average

Both are GCC only and keep the rest of MPNN_GCC, including the initial weights of every layer they
share with it at the same seed.
"""

import torch
import torch.nn.functional as F

from pysoundloc.pysoundloc.utils.math import grid_argmax

from ..feature_extractors.graph_features import build_graph_batch_from_input
from .gnn_relgeo import relative_geometry
from .mpnn_gcc import MPNN_GCC


class MpnnBranchControl(MPNN_GCC):
    """MPNN_GCC.forward with the branch in its own method, `branch`. Subclasses change only that."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        if self.edge_feature_type != "gcc" or self.pair_skip != "raw" or self.output_target != "grid":
            raise ValueError("The MPNN controls support only GCC pairs, pair_skip: raw and grid targets")

    def branch(self, edge_emb, edge_index, n_samples, n_mics):
        """(n_directed_pairs, emb_dim) -> the two (n_samples, n_pairs, node_hid) inputs of F, for i and j."""
        raise NotImplementedError

    def forward(self, x):
        n_samples, n_mics, _ = x["signal"].shape
        data = build_graph_batch_from_input(
            x,
            sr=self.sr,
            n_edge_bins=self.n_edge_features,
            is_metadata_aware=self.is_metadata_aware,
            use_rt60_as_metadata=self.use_rt60_as_metadata,
            metadata_dim=self.metadata_dim,
            abs_gcc=False,
            normalize_gcc=True,
            gcc_dft=self.features_config.get("gcc_dft", "full"),
            gcc_n_dft=self.features_config.get("gcc_n_dft", 1024),
            gcc_hop_size=self.features_config.get("gcc_hop_size", 512),
        )
        src, dst = data.edge_index
        geometry = relative_geometry(data.array[src], data.array[dst])
        edge_emb = self.edge_encoder(torch.cat([data.edge_attr, geometry], dim=1))

        h_i, h_j = self.branch(edge_emb, data.edge_index, n_samples, n_mics)

        _, _, pair_edge_idx = self._pair_indices(n_mics, edge_emb.device)
        pairs = data.edge_attr.reshape(n_samples, -1, data.edge_attr.size(-1))[:, pair_edge_idx]
        y = self.relation_fusion_network(self.pairwise_relation_network(torch.cat([h_i, h_j, pairs], dim=-1)))

        n = self.n_likelihood_grid_points_per_axis
        grid = y.reshape(-1, n, n)
        return {"grid": grid,
                "source_coordinates": grid_argmax(grid, x["metadata"]["global"]["room_dims"][:, :2])}


class MpnnNoExchangeNet(MpnnBranchControl):
    def branch(self, edge_emb, edge_index, n_samples, n_mics):
        # Every directed pair is its own node. Without edges GCNConv adds only the self-loop: W z + b.
        no_edges = edge_index.new_empty((2, 0))
        z0 = self.edge2node.proj(edge_emb)
        z1 = F.gelu(self.n_norm1(self.gnn1(z0, no_edges) + z0))
        z2 = self.n_norm2(self.gnn2(z1, no_edges) + z1)

        i, j, pair_ij = self._pair_indices(n_mics, edge_emb.device)
        pair_ji = j * (n_mics - 1) + i   # position of (j, i), i < j, in the directed edge list
        z2 = z2.reshape(n_samples, -1, self.node_hid)
        return z2[:, pair_ij], z2[:, pair_ji]


class MpnnNoGcnNet(MpnnBranchControl):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        del self.gnn1, self.gnn2, self.n_norm1, self.n_norm2

    def branch(self, edge_emb, edge_index, n_samples, n_mics):
        h = self.edge2node(edge_emb, edge_index, n_samples * n_mics).reshape(n_samples, n_mics, -1)
        i, j, _ = self._pair_indices(n_mics, edge_emb.device)
        return h[:, i], h[:, j]
