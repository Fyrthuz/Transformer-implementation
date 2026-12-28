import torch
from transformer_impl.position import get_position
from transformer_impl.config import ModelConfig


class TransformerEmbedding(torch.nn.Module):
    def __init__(self, vocab_size, config: ModelConfig):
        super().__init__()
        emb_drop = config.embedding_dropout if config.embedding_dropout is not None else config.dropout
        self.token_embedding = torch.nn.Embedding(vocab_size, config.d_model)
        self.dropout = torch.nn.Dropout(p=emb_drop)
        self.pos_type = config.position.type
        self.apply_to_qk = getattr(config.position, "apply_to_qk", True)

        # When RoPE/YaRN/ALiBi are handled inside attention layers, embedding is dropout-only
        if self.pos_type in ("alibi",) or (self.pos_type in ("rope", "yarn") and self.apply_to_qk):
            self.position_encoding = None
        else:
            self.position_encoding = get_position(
                config.position.type,
                config.d_model,
                dropout=emb_drop,
                max_len=config.position.max_len,
                rope_theta=config.position.rope_theta,
                yarn_scale=getattr(config.position, "yarn_scale", 2.0),
                original_max_len=getattr(config.position, "original_max_len", 512),
            )

    def forward(self, x, position_offset: int = 0):
        emb = self.token_embedding(x)
        if self.position_encoding is None:
            return self.dropout(emb)
        try:
            return self.position_encoding(emb, position_offset=position_offset)
        except TypeError:
            return self.position_encoding(emb)
