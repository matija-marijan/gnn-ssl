"""Microphone graph shared by the published GNN designs of 0e queue 3 (array_agnostic_ssl.py, micgraphnet.py).

Complete graph over the microphones. Node = microphone coordinates (3-D). Every ordered pair (i, j),
i != j, carries GNN-SSL's pair features as seen from microphone i:

    x_ij = [GCC-PHAT or SLF of (i, j) | p_i | p_j | room dims]

The extraction is MPNN's (graph_features.py): for i < j the features equal those GNN-SSL's F gets; for
i > j the GCC lag axis and the two coordinates are swapped (the SLF map is the same for both orders).

Tensors are dense: edges[b, i, k] belongs to microphone i and its k-th neighbour (j = 0..M-1 without i),
so a mean over dim 2 averages what microphone i collects from the other M - 1.
"""

import torch
import torch.nn as nn

from ..feature_extractors.graph_features import (
    _build_complete_directed_edge_index, build_graph_batch_from_input, build_slf_graph_batch_from_input,
)


class DirectedPairFeatures(nn.Module):
    """x -> edges (batch, n_mics, n_mics - 1, n_features), mics (batch, n_mics, 3)."""

    def __init__(self, config):
        super().__init__()
        features, dataset = config["features"], config["features"]["dataset"]
        common = {
            "sr": dataset["sr"],
            "is_metadata_aware": config["is_metadata_aware"],
            "use_rt60_as_metadata": dataset["use_rt60_as_metadata"],
            "metadata_dim": dataset["metadata_dim"],
        }
        extractor = config["pairwise_feature_extractor"]
        if extractor == "gcc_phat":
            self.build_graph = build_graph_batch_from_input
            self.options = {
                **common, "n_edge_bins": features["n_gcc_phat_bins"],
                # GNN-GCC's GccPhat: signed, divided per pair by the maximum of the central bins
                "abs_gcc": False, "normalize_gcc": True,
                "gcc_dft": features["gcc_dft"], "gcc_n_dft": features["gcc_n_dft"],
                "gcc_hop_size": features["gcc_hop_size"],
            }
        elif extractor == "spatial_likelihood_grid":
            self.build_graph = build_slf_graph_batch_from_input
            self.options = {**common, "n_grid_points": config["targets"]["n_points_per_axis"]}
        else:
            raise ValueError("pairwise_feature_extractor must be 'gcc_phat' or 'spatial_likelihood_grid'")

    def forward(self, x):
        batch_size, n_mics = x["signal"].shape[:2]
        graph = self.build_graph(x, **self.options)
        edges = graph.edge_attr.reshape(batch_size, n_mics, n_mics - 1, -1)
        return edges, graph.array.reshape(batch_size, n_mics, 3)


def pair_states(h):
    """Node states (batch, n_mics, dim) -> h_i, h_j of every ordered pair, in the layout of the edges."""
    batch_size, n_mics, dim = h.shape
    receiver, neighbour = _build_complete_directed_edge_index(n_mics, h.device)
    shape = (batch_size, n_mics, n_mics - 1, dim)
    return h[:, receiver].reshape(shape), h[:, neighbour].reshape(shape)
