"""Sliding-window cross-attention adapted from UniCure. See ATTRIBUTION.md."""
import torch
from torch import nn


class FlexPert(nn.Module):
    """Adapt UniCure.pertrub_forward to BON latent dimensions and binary output."""
    def __init__(self, vector_dim=128, window_size=32, slide_step=16,
                 attention_dim=64, dropout=0.1):
        super().__init__()
        if not 0 < window_size <= vector_dim or not 0 < slide_step <= window_size:
            raise ValueError('FlexPert requires 0 < stride <= window <= vector dimension')
        if (vector_dim - window_size) % slide_step:
            raise ValueError('FlexPert windows must cover the complete vector')
        if attention_dim < 1:
            raise ValueError('Attention dimension must be positive')
        self.vector_dim, self.window_size, self.slide_step = vector_dim, window_size, slide_step
        self.query_map = nn.Linear(window_size, attention_dim)
        self.key_map = nn.Linear(window_size, attention_dim)
        self.value_map = nn.Linear(window_size, attention_dim)
        self.dropout = nn.Dropout(dropout)
        flat_dim = (1 + (vector_dim - window_size) // slide_step) * attention_dim
        self.fusion_decoder = nn.Sequential(nn.Linear(flat_dim, flat_dim), nn.ReLU(),
                                             nn.Dropout(dropout), nn.Linear(flat_dim, flat_dim))
        self.decoder = nn.Sequential(nn.Linear(flat_dim, vector_dim), nn.ReLU(),
                                    nn.Dropout(dropout), nn.Linear(vector_dim, 1))

    def forward(self, cell, drug):
        if cell.ndim != 2 or drug.shape != cell.shape or cell.shape[1] != self.vector_dim:
            raise ValueError('FlexPert expects aligned [batch, vector_dim] inputs')
        query = self.dropout(self.query_map(cell.unfold(-1, self.window_size, self.slide_step)))
        windows = drug.unfold(-1, self.window_size, self.slide_step)
        key, value = self.dropout(self.key_map(windows)), self.dropout(self.value_map(windows))
        attention = torch.softmax(torch.bmm(query, key.transpose(1, 2)) / key.size(-1)**0.5, dim=-1)
        fused = torch.bmm(attention, value).flatten(start_dim=1)
        return self.decoder(self.fusion_decoder(fused))
