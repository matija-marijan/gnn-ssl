"""MPNN without relative geometry: the edge encoder no longer sees the unit vector and log distance.

The absolute coordinates of both microphones and the room dimensions stay in the metadata, as in
GNN-SSL. Everything else is MPNN_GCC's (`edge_feature_type: slf` gives the SLF version). With
gnn_relgeo.py this is the 2x2 that splits MPNN-GCC's gain over GNN-GCC into geometry inputs and
message passing (DECISIONS 2026-12-29 "queue 2 plan").
"""

from .graph_rel_net import EdgeEncoder
from .mpnn_gcc import MPNN_GCC

N_RELATIVE_GEOMETRY = 4   # unit vector (3) + log distance (1), the last columns of the encoder input


class EdgeEncoderNoRelativeGeometry(EdgeEncoder):
    """EdgeEncoder on the pair features only; drops the relative geometry MPNN_GCC.forward appends."""

    def __init__(self, edge_dim, emb_dim):
        super().__init__(edge_dim - N_RELATIVE_GEOMETRY, emb_dim)   # EdgeEncoder adds these 4 itself

    def forward(self, edge_attr):
        return super().forward(edge_attr[:, :-N_RELATIVE_GEOMETRY])


class MpnnNoRelativeGeometryNet(MPNN_GCC):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        n_pair_inputs = self.edge_encoder.edge_encoder[0].in_features - N_RELATIVE_GEOMETRY
        self.edge_encoder = EdgeEncoderNoRelativeGeometry(n_pair_inputs, self.emb_dim)
