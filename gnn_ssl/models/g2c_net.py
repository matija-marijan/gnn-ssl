"""G2C-NET, adapted: GNN-SSL with attention pooling over the microphone pairs.

Yue & Hu, "G2C-NET: A Grid-to-Continuous Neural Network for Sound Source Localization in
Distributed Microphone Networks", Interspeech 2026 (docs/LITERATURE.md §11.1). Their APFA
module replaces GNN-SSL's plain mean over the pair embeddings U = {u_l} before G (Eq. 6-8):

    K = ReLU(U W_k),  V = ReLU(U W_v)          (linear + ReLU, latent size d)
    alpha = softmax(q K^T / sqrt(d))           (q: one learned query; softmax over the pairs)
    h = G(sum_l alpha_l v_l)

F, the metadata and the 25x25 grid output are GNN-SSL's (GnnSslNet). G keeps GNN-SSL's
relation-fusion MLP, with input size d. Their CPE module (local soft-argmax trained with a
coordinate loss) is a loss here: gnn_ssl/coordinate_loss.py. 0e wave 1, DECISIONS 2026-12-25
"0e plan updated"; d is set in the model config (G2C-NET: 512; ours keeps the parameter cap).
"""

import math

import torch
import torch.nn as nn

from .base.mlp import MLP
from .gnn_ssl import SIGNAL_KEY, GnnSslNet


class AttentionPairPooling(nn.Module):
    """APFA: attention pooling over the pair embeddings, then G (replaces RelationFusionNetwork)."""

    def __init__(self, n_input_features, attention_dim, n_output_features,
                 activation="relu", output_activation=None, batch_norm=False,
                 dropout_rate=0, n_layers=3, signal_key=None):
        super().__init__()
        self.attention_dim = attention_dim
        self.signal_key = signal_key
        self.key = nn.Sequential(nn.Linear(n_input_features, attention_dim), nn.ReLU())
        self.value = nn.Sequential(nn.Linear(n_input_features, attention_dim), nn.ReLU())
        self.query = nn.Parameter(torch.randn(attention_dim) / math.sqrt(attention_dim))
        # G as in RelationFusionNetwork (hidden size = pair-embedding size), input size d
        self.relation_fusion_network = MLP(attention_dim, n_output_features, n_input_features,
                                           n_layers, activation, output_activation,
                                           batch_norm, dropout_rate)

    def attention_weights(self, pairs):
        """alpha: (batch, n_pairs), sums to 1 over the pairs."""
        scores = self.key(pairs) @ self.query / math.sqrt(self.attention_dim)
        return torch.softmax(scores, dim=1)

    def forward(self, x):
        pairs = x[self.signal_key] if self.signal_key is not None else x
        # pairs.shape == (batch_size, n_pairs, n_pairwise_features)
        alpha = self.attention_weights(pairs)
        pooled = (alpha.unsqueeze(-1) * self.value(pairs)).sum(dim=1)
        return self.relation_fusion_network(pooled)


class G2cNet(GnnSslNet):
    """GnnSslNet with APFA pooling (model.attention_dim = d)."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        c = self.config
        self.relation_fusion_network = AttentionPairPooling(
            self.n_pairwise_features, int(c["attention_dim"]), self.n_output_features,
            c["activation"], c["output_activation"], c["batch_norm"], c["dropout_rate"],
            c["n_layers"], SIGNAL_KEY,
        )
