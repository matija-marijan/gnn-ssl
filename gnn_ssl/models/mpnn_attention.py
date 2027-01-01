"""MPNN-GCC with attention instead of its 2 GCN layers (0e wave 2).

MPNN-GCC (uniform weights) gives every microphone the same average of all microphones. Here each
microphone weights the others itself, from their states and the encoded pair between them:

    model.attention: gatv2         GATv2Conv: the pair embedding only sets the weights
                     transformer   TransformerConv: the pair embedding sets the weights and is part of the message

Stock PyG layers with model.attention_heads heads; 128 features in and out, as the GCN layers. Everything
else is MPNN_GCC's: edge encoder, per-mic average, residuals, LayerNorms, F, G, and the initial weights of
all shared layers at the same seed. GATv2 with its attention vector at 0 is MPNN-GCC uniform exactly.
"""

import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, TransformerConv

from .mpnn_controls import MpnnBranchControl

ATTENTION = {"gatv2": GATv2Conv, "transformer": TransformerConv}


class MpnnAttentionNet(MpnnBranchControl):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        heads, dim = int(self.config["attention_heads"]), self.node_hid
        if dim % heads:
            raise ValueError(f"node_hid ({dim}) must be divisible by attention_heads ({heads})")
        # After super().__init__, so the other layers keep MPNN-GCC's initial weights
        conv = ATTENTION[self.config["attention"]]
        self.gnn1 = conv(dim, dim // heads, heads=heads, edge_dim=self.emb_dim)
        self.gnn2 = conv(dim, dim // heads, heads=heads, edge_dim=self.emb_dim)

    def branch(self, edge_emb, edge_index, n_samples, n_mics):
        h0 = self.edge2node(edge_emb, edge_index, n_samples * n_mics)
        h1 = F.gelu(self.n_norm1(self.gnn1(h0, edge_index, edge_emb) + h0))
        h2 = self.n_norm2(self.gnn2(h1, edge_index, edge_emb) + h1)
        h2 = h2.reshape(n_samples, n_mics, self.node_hid)
        i, j, _ = self._pair_indices(n_mics, edge_emb.device)
        return h2[:, i], h2[:, j]
