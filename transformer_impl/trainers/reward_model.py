import os
import torch
from .base import BaseTrainer
from transformer_impl.reward_model import RewardModel
from transformer_impl.losses import bradley_terry_loss


class RewardModelTrainer(BaseTrainer):
    """Trains a Bradley-Terry Reward Model on preference pairs (chosen, rejected)."""

    def __init__(self, cfg, model, dataset_output, device):
        if isinstance(model, RewardModel):
            rm = model
        else:
            rm = RewardModel(model, pad_token_id=dataset_output.pad_token_id)
        super().__init__(cfg, rm, dataset_output, device)
        self.margin = getattr(self.stage_cfg, "margin", 0.0)
        self._last_metrics: dict[str, float] = {}

    def train_step(self, batch):
        chosen = self._tensor(batch["chosen"])
        rejected = self._tensor(batch["rejected"])

        with torch.amp.autocast("cuda", enabled=self.scaler is not None):
            r_chosen = self.model(chosen)
            r_rejected = self.model(rejected)
            loss, metrics = bradley_terry_loss(r_chosen, r_rejected, margin=self.margin)

        self._last_metrics = metrics
        if self.logger and self.global_step % self.log_interval == 0:
            self.logger.log_scalar("Train/RM_Accuracy", metrics["accuracy"], self.global_step)
            self.logger.log_scalar("Train/RM_Margin", metrics["reward_margin"], self.global_step)
        return loss

    def eval_step(self, batch):
        chosen = self._tensor(batch["chosen"])
        rejected = self._tensor(batch["rejected"])
        r_chosen = self.model(chosen)
        r_rejected = self.model(rejected)
        loss, metrics = bradley_terry_loss(r_chosen, r_rejected, margin=self.margin)
        self._last_metrics = metrics
        return loss

    def _save_checkpoint(self, final=False):
        super()._save_checkpoint(final=final)
        if final:
            rm_path = os.path.join(self.ckpt_dir, "best_reward_model.pt")
            self.model.save(rm_path, metadata={"global_step": self.global_step, "metrics": self._last_metrics})
