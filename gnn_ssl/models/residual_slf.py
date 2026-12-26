"""Residual SLF: GNN-SLF that predicts a correction to the SLF baseline's map.

output = minmax(sum over pairs of the per-pair SLF maps) + G(mean over pairs of F(x_ij))

The per-pair SLF maps are GNN-SLF's own input features (SpatialLikelihoodGrid ->
pysoundloc compute_pairwise_srp_grids, 10 correlation neighbours, 8192-point DFT), the same
function and settings as the SLF baseline (pysoundloc models.srp_phat), whose map is their
plain sum. minmax rescales that sum to [0, 1] per sample (the target grid's range) and does
not move its argmax. G's last layer starts at zero, so the untrained model is the SLF
baseline, and training learns only what to change. F, G, the metadata and the grid output
are GnnSslNet's (gnn_slf config); no extra parameters.

Why (DECISIONS 2026-12-24 "grid / decoding / loss angle closed", 2026-12-25 "0e plan updated"):
SLF is more precise on easy samples than the NNs (h1 cut1s, 7 mics: median 0.12 vs 0.25 m),
the NN maps are flat at the top, and the SLF NNs underfit.
"""

import torch
import torch.nn as nn

from pysoundloc.pysoundloc.utils.math import grid_argmax

from .gnn_ssl import SIGNAL_KEY, GnnSslNet


class ResidualSlfNet(GnnSslNet):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        if self.config["pairwise_feature_extractor"] != "spatial_likelihood_grid":
            raise ValueError("ResidualSlfNet needs pairwise_feature_extractor: spatial_likelihood_grid")
        if self.output_target != "grid":
            raise ValueError("ResidualSlfNet needs targets.type: grid")
        self.n_cells = self.n_likelihood_grid_points_per_axis ** 2
        self.slf_weight = 1.0   # fixed here; learned in residual_slf_v2.py
        last = self.relation_fusion_network.relation_fusion_network.layers[-1][0]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, x, estimate_coords=False):
        x = self.on_input_hook(x)
        pairs = self.pairwise_relation_network
        n_mics = x[SIGNAL_KEY].shape[1]
        relations, slf_sum = [], None
        for i in range(n_mics):
            for j in range(i + 1, n_mics):
                x_ij = pairs.on_start_hook(x, i, j)   # [SLF_ij (n_cells) | metadata]
                slf_ij = x_ij[:, :self.n_cells]
                slf_sum = slf_ij if slf_sum is None else slf_sum + slf_ij
                relations.append(pairs.pairwise_relation_network(x_ij))
        if not relations:
            raise ValueError(f"No pairs can be formed from {n_mics} channel(s)")

        correction = self.relation_fusion_network.relation_fusion_network(
            torch.stack(relations, dim=1).mean(dim=1))
        low = slf_sum.min(dim=1, keepdim=True)[0]
        high = slf_sum.max(dim=1, keepdim=True)[0]
        base = (slf_sum - low) / (high - low).clamp(min=1e-8)
        y = self.slf_weight * base + correction

        batch_size = y.shape[0]
        n = self.n_likelihood_grid_points_per_axis
        grid = y.reshape(batch_size, n, n)
        return {
            "grid": grid,
            "source_coordinates": grid_argmax(grid, x["metadata"]["global"]["room_dims"][:, :2]),
        }
