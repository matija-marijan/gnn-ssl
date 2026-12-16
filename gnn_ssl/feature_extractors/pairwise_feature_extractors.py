import torch

from torch.nn import Module

from pysoundloc.pysoundloc.gcc import gcc_phat_pairs
from pysoundloc.pysoundloc.srp import compute_pairwise_srp_grids


# Every pairwise feature extractor inherits from the torch.nn.Module class
# and has a n_output variable.
# Furthermore, it implements a "forward" function with three parameters:
# A tensor x and two indices i and j


class GccPhat(Module):
    def __init__(self, sr, n_bins, normalize=True,
                 dft="full", n_dft=1024, hop_size=512):
        self.sr = sr
        self.n_output = n_bins
        self.normalize = normalize
        # GCC-PHAT DFT mode (features.gcc_dft); see pysoundloc gcc.gcc_phat_pairs
        self.dft = dft
        self.n_dft = n_dft
        self.hop_size = hop_size
        super().__init__()
    
    def forward(self, x, i, j):
        x_i = x["signal"][:, i]
        x_j = x["signal"][:, j]

        batch_size, n_signal = x_i.shape
        results = []

        results = gcc_phat_pairs(x_i, x_j, self.sr, dft=self.dft,
                                 n_dft=self.n_dft, hop_size=self.hop_size)[0]
        # Only select central self.n_output
        start = (results.shape[1] - self.n_output) // 2
        end = start + self.n_output
        results = results[:, start:end]

        if results.shape[1] < self.n_output:
            pad = self.n_output - results.shape[1]
            results = torch.nn.functional.pad(results, (0, pad))

        if self.normalize:
            results /= results.max(dim=1, keepdims=True)[0]
        return results


class SpatialLikelihoodGrid(Module):
    def __init__(self, sr, n_grid_points, flatten=True, normalize=False):
        super().__init__()
        self.sr = sr
        self.n_grid_points = n_grid_points

        self.flatten = flatten
        self.normalize = normalize

        if flatten:
            self.n_output = n_grid_points**2
        else:
            self.n_output = (n_grid_points, n_grid_points)
    
    def forward(self, x, i, j):
        x_i = x["signal"][:, i]
        x_j = x["signal"][:, j]

        # Same metadata layout as MetadataAwarePairwiseFeatureExtractor; the
        # grid is 2-D, so only x, y are used (as in ArrayWiseSpatialLikelihoodGrid).
        metadata = x["metadata"] if "metadata" in x else x
        mic_i_coords = metadata["local"]["mic_coordinates"][:, i, :2]
        mic_j_coords = metadata["local"]["mic_coordinates"][:, j, :2]
        room_dims = metadata["global"]["room_dims"][..., :2]

        grids = compute_pairwise_srp_grids(
            x_i, x_j, self.sr,
            mic_i_coords, mic_j_coords,
            room_dims,
            n_grid_points=self.n_grid_points
        )

        if self.flatten:
            grids = grids.flatten(start_dim=1)
            if self.normalize:
                grids /= grids.max(dim=-1)[0].unsqueeze(1)

        return grids

   
class MetadataAwarePairwiseFeatureExtractor(Module):
    def __init__(self, n_input, pairwise_feature_extractor=None,
                 is_metadata_aware=True, use_rt60_as_metadata=True,
                 metadata_dim=3):
        super().__init__()

        self.pairwise_feature_extractor = pairwise_feature_extractor
        
        if pairwise_feature_extractor is None:
            self.n_output = 2*n_input # 2 channels will be concatenated
        else:
            self.n_output = pairwise_feature_extractor.n_output

        self.is_metadata_aware = is_metadata_aware
        self.use_rt60_as_metadata = use_rt60_as_metadata
        self.metadata_dim = metadata_dim

        if is_metadata_aware:
            self.n_output += 3*self.metadata_dim

            if use_rt60_as_metadata:
                self.n_output += 1

    def forward(self, x, i, j):
        # 1. Apply pairwise feature extractor, if provided. Else, simply concat the signals
        if self.pairwise_feature_extractor is not None:
            x_ij = self.pairwise_feature_extractor(x, i, j)
        else:
            x_ij = torch.cat([x["signal"][:, i], x["signal"][:, j]], dim=1)

        if not self.is_metadata_aware:
            return x_ij
        
        # 2. Concatenate local metadata
        metadata = x["metadata"] if "metadata" in x else x
        mic_coords = metadata["local"]["mic_coordinates"]
        room_dims = metadata["global"]["room_dims"]
        x_ij = torch.cat([
            x_ij,
            mic_coords[:, i, :self.metadata_dim].flatten(start_dim=1),
            mic_coords[:, j, :self.metadata_dim].flatten(start_dim=1),
            room_dims[:, :self.metadata_dim],
        ], dim=1)

        if not self.use_rt60_as_metadata:
            return x_ij

        # 3. Concatenate global_metadata        
        rt60 = metadata["global"]["rt60"]
        x_ij = torch.cat([x_ij, rt60], dim=1)

        return x_ij


class ArrayWiseSpatialLikelihoodGrid(Module):
    """
    Compute the cumulative Spatial Likelihood Function (SLF)
    using the signals of a microphone array, their respective microphone coordinates
    and the room dimensions.

    If microphone_wise == True, one cumulative SLF will be produced for each microphone,
    using the correlations between it and the other ones.
    """

    def __init__(self, sr, n_grid_points, flatten=True, thickness=10):
        super().__init__()
        self.sr = sr
        self.n_grid_points = n_grid_points
        self.thickness = thickness

        self.flatten = flatten
        if flatten:
            self.n_output = n_grid_points**2
        else:
            self.n_output = (n_grid_points, n_grid_points)

    def forward(self, x):
        x_signal = x["signal"]
        mic_coords = x["metadata"]["local"]["mic_coordinates"]
        room_dims = x["metadata"]["global"]["room_dims"]
        if x_signal.ndim == 3:
            # Single array
            x_signal = x_signal.unsqueeze(1)
        if mic_coords.ndim == 3:
            # Single array metadata
            mic_coords = mic_coords.unsqueeze(1)
        batch_size, n_arrays, n_array, n_signal = x_signal.shape

        grids = x_signal.new_zeros((
            batch_size, n_arrays,
            self.n_grid_points, self.n_grid_points
        ))

        for k in range(n_arrays):
            for i in range(n_array):
                for j in range(i + 1, n_array):
                    grid_ij = compute_pairwise_srp_grids(
                            x_signal[:, k, i], x_signal[:, k, j], self.sr,
                            mic_coords[:, k, i, :2], mic_coords[:, k, j, :2],
                            room_dims[..., :2], n_grid_points=self.n_grid_points,
                            n_correlation_neighbours=self.thickness
                    )
                    grids[:, k] += grid_ij

        if self.flatten:
            grids = grids.flatten(start_dim=2)
            
        # Normalize grids
        # Only works on flattened!
        max_grids = grids.max(dim=2)[0].unsqueeze(2)
        grids /= max_grids

        x["signal"] = grids
        return x
