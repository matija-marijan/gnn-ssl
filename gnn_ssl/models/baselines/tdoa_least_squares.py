import torch.nn as nn

from pysoundloc.pysoundloc.models import tdoa_least_squares_ssl


class TdoaLeastSquares(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.targets_config = config["targets"]
        self.features_config = config["features"]
        self.n_points_per_axis = self.targets_config["n_points_per_axis"]
        self.sr = self.features_config["dataset"]["sr"]

    def forward(self, x):
        mic_signals = x["signal"]
        mic_coords = x["metadata"]["local"]["mic_coordinates"][..., :2]
        room_dims = x["metadata"]["global"]["room_dims"][..., :2]

        source_coordinates, grid = tdoa_least_squares_ssl(
            mic_signals,
            mic_coords,
            room_dims,
            self.sr,
            self.n_points_per_axis,
            # GCC-PHAT DFT mode (features.gcc_dft); see pysoundloc gcc.gcc_phat_pairs
            gcc_dft=self.features_config.get("gcc_dft", "full"),
            gcc_n_dft=self.features_config.get("gcc_n_dft", 1024),
            gcc_hop_size=self.features_config.get("gcc_hop_size", 512),
        )

        return {
            "source_coordinates": source_coordinates,
            "grid": grid,
        }
