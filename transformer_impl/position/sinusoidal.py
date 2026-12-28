import torch
import math
from . import register_position

@register_position("sinusoidal")
class SinusoidalEncoding(torch.nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000, **kwargs):
        super().__init__()
        self.dropout = torch.nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x, position_offset: int = 0):
        return self.dropout(x + self.pe[:, position_offset:position_offset + x.size(1)])
