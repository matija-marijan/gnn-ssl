"""Grid loss + coordinate loss: G2C-NET's CPE training objective, adapted.

Yue & Hu, Interspeech 2026 (docs/LITERATURE.md §11.1), Eq. 9-11: p_hat = likelihood-weighted
centroid of the (2R + 1)^2 cells around the argmax cell; total loss
    L = L_d + lambda * ||p_hat - p||_2
with L_d the grid loss (here gnn_ssl.metrics.Loss: per-cell L1 to the target grid, as in
every other model) and p the true source position (x, y). G2C-NET: R = 2, lambda = 10.

Adaptations (DECISIONS 2026-12-25 "0e plan updated"):
- Cell coordinates are those of the target grid (pysoundloc create_fixed_size_grids, the grid
  gnn_ssl.metrics.Loss builds the target cone on; axis 0 = x), so the grid loss and the
  coordinate loss agree on where the source is. Not the argmax decoder's k * L / (n - 1):
  the upstream decoder and target grid differ by up to half a cell, and a coordinate loss in
  decoder coordinates would let these models learn to undo that offset, a gain of up to
  ≈ 0.02-0.04 m no other model gets (DECISIONS 2026-12-24: SLF under argmax 0.02-0.04 m
  pessimistic). Every model keeps the same decoder at evaluation.
- Our maps have no output activation and can be negative: the weights are the grid values
  clipped at 0; if all weights in the window are 0, the argmax cell is used (no gradient).
- The validation loss (early stopping, checkpoint choice) is the total loss.
Reported errors stay argmax (evaluate.py); local_soft_argmax gives the side number offline.

Config (targets block, set by the model configs that use it):
    loss_class: gnn_ssl.coordinate_loss.GridCoordinateLoss
    coordinate_loss_weight: lambda
    coordinate_window_radius: R
"""

import torch

from pysoundloc.pysoundloc.utils.grid import create_fixed_size_grids

from .metrics import Loss


def local_soft_argmax(grids, room_dims, radius):
    """(batch, 2) likelihood-weighted centroid of the cells within `radius` of the argmax,
    in the target grid's cell coordinates.

    grids: (batch, n, n); room_dims: (batch, 2) in metres.
    """
    batch_size, n, _ = grids.shape
    cells = create_fixed_size_grids(room_dims.to(grids.dtype), n)[0]   # (batch, 2, n, n): x, y
    flat_idx = grids.detach().flatten(start_dim=1).argmax(dim=1)
    a0, b0 = flat_idx // n, flat_idx % n
    idx = torch.arange(n, device=grids.device)
    in_a = (idx[None, :] - a0[:, None]).abs() <= radius
    in_b = (idx[None, :] - b0[:, None]).abs() <= radius
    weights = grids.clamp(min=0) * (in_a[:, :, None] & in_b[:, None, :])
    total = weights.flatten(start_dim=1).sum(dim=1)

    safe_total = total.clamp(min=torch.finfo(grids.dtype).tiny)
    centroid = (weights[:, None] * cells).flatten(start_dim=2).sum(dim=2) / safe_total[:, None]
    fallback = cells.flatten(start_dim=2)[torch.arange(batch_size, device=grids.device), :, flat_idx]
    return torch.where((total > 0)[:, None], centroid, fallback)


class GridCoordinateLoss(Loss):
    def __init__(self, config, dim=None):
        super().__init__(config, dim=dim)
        if self.network_output_type != "grid":
            raise ValueError("GridCoordinateLoss needs targets.type: grid")
        self.coordinate_loss_weight = float(config["coordinate_loss_weight"])
        self.coordinate_window_radius = int(config["coordinate_window_radius"])

    def forward(self, model_output, targets, mean_reduce=True):
        # Per-cell grid loss, (batch, n, n), then the mean per sample
        grid_loss = super().forward(model_output, targets, mean_reduce=False)
        grid_loss = grid_loss.flatten(start_dim=1).mean(dim=1)

        predicted = local_soft_argmax(model_output["grid"], targets["room_dims"][..., :2],
                                      self.coordinate_window_radius)
        source = targets["source_coordinates"]
        if source.ndim == 3:   # (batch, n_sources, 3): first source
            source = source[:, 0]
        coordinate_error = torch.linalg.norm(predicted - source[:, :2].to(predicted.dtype), dim=1)

        loss = grid_loss + self.coordinate_loss_weight * coordinate_error
        return loss.mean() if mean_reduce else loss
