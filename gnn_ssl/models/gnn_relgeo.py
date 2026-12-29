"""GNN-SSL with MPNN's relative geometry: F also sees where the two microphones are relative to each other.

x_ij = [pair feature | metadata | (p_i - p_j) / d_ij | log d_ij],   d_ij = |p_i - p_j|   (3-D, i < j)

The 4 extra inputs are the ones MPNN gives to its edge encoder (mpnn_gcc.py), with the same formula
and direction. Everything else is GnnSslNet's. With mpnn_norelgeo.py this is the 2x2 that splits
MPNN-GCC's gain over GNN-GCC into geometry inputs and message passing (DECISIONS 2026-12-29
"queue 2 plan").
"""

import torch
import torch.nn as nn

from .base.base_relation_network import PairwiseRelationNetwork
from .gnn_ssl import SIGNAL_KEY, GnnSslNet

N_RELATIVE_GEOMETRY = 4   # unit vector (3) + log distance (1)


def relative_geometry(mic_i, mic_j):
    """(..., 3) coordinates of both microphones -> (..., 4), as in MPNN_GCC.forward."""
    relative_positions = mic_i - mic_j
    distances = torch.norm(relative_positions, dim=-1, keepdim=True)
    return torch.cat([relative_positions / (distances + 1e-8), torch.log(distances + 1e-6)], dim=-1)


class RelativeGeometryHook(nn.Module):
    """Appends the relative geometry to the pair features of the wrapped hook."""

    def __init__(self, hook):
        super().__init__()
        self.hook = hook
        self.n_output = hook.n_output + N_RELATIVE_GEOMETRY

    def forward(self, x, i, j):
        mics = x["metadata"]["local"]["mic_coordinates"][..., :3]
        return torch.cat([self.hook(x, i, j), relative_geometry(mics[:, i], mics[:, j])], dim=1)


class GnnRelativeGeometryNet(GnnSslNet):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        c = self.config
        # F again, with 4 more inputs
        self.pairwise_relation_network = PairwiseRelationNetwork(
            self.on_input_hook.n_output, self.n_pairwise_features,
            RelativeGeometryHook(self.pairwise_relation_network.on_start_hook),
            c["activation"], None, c["init_layers"], c["batch_norm"], c["dropout_rate"],
            n_layers=c["n_layers"], signal_key=SIGNAL_KEY, standalone=c["pairwise_network_only"],
        )
