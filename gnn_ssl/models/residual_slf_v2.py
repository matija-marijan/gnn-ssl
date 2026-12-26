"""Residual SLF v2: residual SLF whose SLF weight is learned.

output = w * minmax(sum over pairs of the per-pair SLF maps) + G(mean over pairs of F(x_ij))

w is one scalar for all samples, trained with the rest (one extra parameter); v1
(residual_slf.py) fixes it at 1. Starting at slf_weight_init = 1 with G's last layer at zero,
the untrained model is the SLF baseline, as in v1. The learned value is `model.slf_weight` in the
checkpoint's state dict.

Why (DECISIONS 2026-12-26): v1 wins on h1 cut1s but loses on hrand cut1s, where it keeps SLF's
wrong peaks. Caveat, same entry: the L1 map loss itself prefers w close to 0 (then v2 = GNN-SLF),
although localisation is best at w = 0.2-0.7.
"""

import torch
import torch.nn as nn

from .residual_slf import ResidualSlfNet


class ResidualSlfLearnedWeightNet(ResidualSlfNet):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.slf_weight = nn.Parameter(torch.tensor(float(self.config["slf_weight_init"])))
