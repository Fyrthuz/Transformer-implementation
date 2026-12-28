import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformer_impl.config import ModelConfig
from transformer_impl.norm import RMSNorm
from .transformer_block import TransformerBlock


class MTPModule(nn.Module):
    """Single Multi-Token Prediction (MTP) module (DeepSeek-V3 style).

    Combines normalized previous hidden state h_prev with normalized embedding
    of the next input token, projects 2*d_model -> d_model, and passes through
    a lightweight TransformerBlock to predict token t + k + 1.
    """

    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__()
        self.norm_h = RMSNorm(config.d_model)
        self.norm_e = RMSNorm(config.d_model)
        self.proj = nn.Linear(config.d_model * 2, config.d_model, bias=False)

        mtp_cfg = copy.deepcopy(config)
        mtp_cfg.residual_type = "standard"
        mtp_cfg.stochastic_depth = 0.0
        # Use standard FFN inside MTP head for lightness when main model uses huge MoE
        if mtp_cfg.ffn.type in ("moe", "deepseek_moe", "expert_choice_moe"):
            mtp_cfg.ffn.type = "swiglu"
        self.block = TransformerBlock(mtp_cfg, layer_idx=layer_idx, num_layers=1)
        self.final_norm = RMSNorm(config.d_model)

    def forward(self, h_prev: torch.Tensor, next_token_emb: torch.Tensor, mask=None) -> torch.Tensor:
        combined = torch.cat([self.norm_h(h_prev), self.norm_e(next_token_emb)], dim=-1)
        h = self.proj(combined)
        h = self.block(h, mask=mask)
        return self.final_norm(h)


class MultiTokenPredictionHead(nn.Module):
    """Sequential stack of K MTP modules predicting future tokens t+2 ... t+1+K."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.mtp_num_heads
        self.loss_coef = config.mtp_loss_coef
        self.modules_list = nn.ModuleList([
            MTPModule(config, layer_idx=k)
            for k in range(self.num_heads)
        ])

    def compute_mtp_loss(
        self,
        hidden_states: torch.Tensor,
        tokens: torch.Tensor,
        token_embedding: nn.Embedding,
        output_layer: nn.Linear,
        loss_fn=None,
        mask_fn=None,
    ) -> torch.Tensor:
        """Compute averaged cross-entropy loss across all K MTP prediction heads.

        Args:
            hidden_states: (B, T_in, D) output of backbone ln_f (for input tokens[:, :T_in])
            tokens: (B, T_full) full token sequence (T_full >= T_in + 1)
        """
        if self.num_heads == 0 or tokens.size(1) < 3:
            return torch.zeros((), device=hidden_states.device, dtype=hidden_states.dtype)

        h = hidden_states
        losses = []
        T_full = tokens.size(1)
        vocab_size = output_layer.out_features

        for k, mtp in enumerate(self.modules_list):
            # Predict tokens[:, k+2:] using hidden states aligned with input tokens[:, :len]
            offset = k + 1
            target_start = k + 2
            if target_start >= T_full:
                break
            seq_len = min(h.size(1) - 1 if k > 0 else h.size(1), T_full - target_start)
            if seq_len <= 0:
                break
            h_slice = h[:, :seq_len]
            emb_next = token_embedding(tokens[:, offset:offset + seq_len])
            targets = tokens[:, target_start:target_start + seq_len]
            mask = mask_fn(seq_len, hidden_states.device) if mask_fn is not None else None

            h = mtp(h_slice, emb_next, mask=mask)
            logits = output_layer(h)
            if loss_fn is not None:
                l = loss_fn(logits.reshape(-1, vocab_size), targets.reshape(-1))
            else:
                l = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))
            losses.append(l)

        if not losses:
            return torch.zeros((), device=hidden_states.device, dtype=hidden_states.dtype)
        return self.loss_coef * (sum(losses) / len(losses))

    @torch.no_grad()
    def predict_draft_tokens(
        self,
        hidden_last: torch.Tensor,
        first_token_id: torch.Tensor,
        token_embedding: nn.Embedding,
        output_layer: nn.Linear,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Generate K draft tokens from the last backbone hidden state for speculative decoding.

        Args:
            hidden_last: (B, 1, D)
            first_token_id: (B, 1) the token predicted by the main LM head
        Returns:
            draft_ids: (B, K)
            draft_probs: list of K tensors each of shape (B, V)
        """
        h = hidden_last
        cur_tok = first_token_id
        draft_ids = []
        draft_probs = []
        for mtp in self.modules_list:
            emb = token_embedding(cur_tok)
            h = mtp(h, emb, mask=None)
            logits = output_layer(h[:, -1:, :]).squeeze(1)
            if temperature <= 0.0:
                probs = F.softmax(logits.float(), dim=-1)
                next_tok = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax((logits / temperature).float(), dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            draft_ids.append(next_tok)
            draft_probs.append(probs)
            cur_tok = next_tok
        return torch.cat(draft_ids, dim=1), draft_probs
