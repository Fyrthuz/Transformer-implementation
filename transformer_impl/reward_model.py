import torch
import torch.nn as nn


class RewardModel(nn.Module):
    """Scalar Reward Model wrapping a Transformer backbone.

    Scores each sequence by extracting the backbone hidden state at the last
    non-padding token and projecting it through a scalar linear head.
    """

    def __init__(self, backbone: nn.Module, pad_token_id: int = 0):
        super().__init__()
        self.backbone = backbone
        self.pad_token_id = pad_token_id
        d_model = backbone.cfg.model.d_model
        self.reward_head = nn.Linear(d_model, 1, bias=False)

    def forward(self, input_ids: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            mask = self.backbone.generate_causal_mask(input_ids.size(1), input_ids.device)
        hidden = self.backbone.forward_hidden(input_ids, mask=mask)  # (B, T, D)

        # Find index of last non-pad token per sequence
        non_pad = (input_ids != self.pad_token_id)
        lengths = non_pad.sum(dim=1)
        last_idx = (lengths - 1).clamp(min=0, max=input_ids.size(1) - 1)
        batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
        last_hidden = hidden[batch_idx, last_idx]  # (B, D)
        return self.reward_head(last_hidden).squeeze(-1)  # (B,)

    def save(self, path: str, metadata: dict | None = None):
        import os
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save({
            "reward_model_state_dict": self.state_dict(),
            "pad_token_id": self.pad_token_id,
            "metadata": metadata or {},
        }, path)

    @classmethod
    def load_into(cls, backbone: nn.Module, path: str, device: str | torch.device = "cpu") -> "RewardModel":
        ckpt = torch.load(path, map_location=device, weights_only=True)
        pad_id = ckpt.get("pad_token_id", 0)
        rm = cls(backbone, pad_token_id=pad_id).to(device)
        state = ckpt.get("reward_model_state_dict", ckpt)
        rm.load_state_dict(state, strict=False)
        return rm
