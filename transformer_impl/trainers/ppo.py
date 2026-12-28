import os
import copy
import warnings
import torch
from .base import BaseTrainer
from transformer_impl.losses import ppo_loss_with_value
from transformer_impl.reward_model import RewardModel


class PPOTrainer(BaseTrainer):
    def __init__(self, cfg, model, dataset_output, device):
        model.add_value_head()
        super().__init__(cfg, model, dataset_output, device)
        self.kl_coef = self.stage_cfg.kl_coef
        self.clip_range = self.stage_cfg.clip_range
        self.vf_coef = self.stage_cfg.vf_coef
        self.max_gen_length = self.stage_cfg.max_gen_length
        self.gamma = getattr(self.stage_cfg, "gamma", 1.0)
        self.gae_lambda = getattr(self.stage_cfg, "gae_lambda", 0.95)
        self.normalize_rewards = getattr(self.stage_cfg, "normalize_rewards", True)
        self._reward_mean = 0.0
        self._reward_var = 1.0
        self._reward_count = 0

        self.ref_model = self._build_reference_model()
        self.reward_model = self._load_reward_model(getattr(self.stage_cfg, "reward_model_path", None))

    def _build_reference_model(self):
        ref_model = copy.deepcopy(self.model)
        for param in ref_model.parameters():
            param.requires_grad = False
        ref_model.eval()
        return ref_model

    def _load_reward_model(self, rm_path: str | None) -> RewardModel | None:
        if rm_path and os.path.exists(rm_path):
            rm_backbone = copy.deepcopy(self.ref_model)
            rm = RewardModel.load_into(rm_backbone, rm_path, device=self.device)
            rm.eval()
            for p in rm.parameters():
                p.requires_grad = False
            print(f"  PPO: loaded trained RewardModel from {rm_path}")
            return rm
        warnings.warn(
            "PPOTrainer: no reward_model_path provided; using simulated Gaussian rewards. "
            "Train one with `python run.py train_rm` and set ppo.reward_model_path.",
            UserWarning,
        )
        return None

    def _get_train_data(self):
        return self.dataset_output.train_data

    @torch.no_grad()
    def _reward_model_score(self, responses: torch.Tensor) -> torch.Tensor:
        if self.reward_model is not None:
            scores = self.reward_model(responses)
        else:
            scores = torch.randn(responses.size(0), device=self.device)
        if self.normalize_rewards and scores.numel() > 1:
            batch_mean = scores.mean().item()
            batch_var = scores.var(unbiased=False).item()
            self._reward_count += 1
            alpha = 1.0 / self._reward_count
            self._reward_mean = (1 - alpha) * self._reward_mean + alpha * batch_mean
            self._reward_var = (1 - alpha) * self._reward_var + alpha * batch_var
            scores = (scores - self._reward_mean) / (self._reward_var ** 0.5 + 1e-6)
        return scores

    def _compute_gae(self, rewards: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Generalized Advantage Estimation over sequence horizon."""
        if values.dim() == 1:
            return rewards, rewards - values
        B, T = values.shape
        # Place scalar outcome reward at the final token position
        token_rewards = torch.zeros_like(values)
        token_rewards[:, -1] = rewards
        advantages = torch.zeros_like(values)
        last_gae = torch.zeros(B, device=values.device, dtype=values.dtype)
        for t in reversed(range(T)):
            next_val = values[:, t + 1] if t < T - 1 else torch.zeros(B, device=values.device, dtype=values.dtype)
            delta = token_rewards[:, t] + self.gamma * next_val - values[:, t]
            last_gae = delta + self.gamma * self.gae_lambda * last_gae
            advantages[:, t] = last_gae
        returns = advantages + values
        return returns, advantages

    def train_step(self, batch):
        if isinstance(batch, dict) and "prompt" in batch:
            prompts = self._tensor(batch["prompt"])
        elif isinstance(batch, torch.Tensor):
            prompts = batch.to(self.device)
        else:
            prompts = self._tensor(batch)

        with torch.no_grad():
            responses = self.model.generate(
                prompts,
                max_new_tokens=self.max_gen_length,
                temperature=0.7,
                eos_token_id=self.pad_token_id,
                device=self.device,
                use_cache=True,
            )
            rewards = self._reward_model_score(responses)
            old_log_probs = self._batch_log_probs(self.model, responses)
            ref_log_probs = self._batch_log_probs(self.ref_model, responses)
            kl_penalty = self.kl_coef * (ref_log_probs - old_log_probs)
            adjusted_rewards = rewards + kl_penalty
            values_seq = self.model.forward_value(responses)
            returns_seq, adv_seq = self._compute_gae(adjusted_rewards, values_seq)
            returns = returns_seq.mean(dim=-1) if returns_seq.dim() > 1 else returns_seq
            advantages = adv_seq.mean(dim=-1) if adv_seq.dim() > 1 else adv_seq

        new_log_probs = self._batch_log_probs(self.model, responses)
        new_values_seq = self.model.forward_value(responses)
        new_values = new_values_seq.mean(dim=-1) if new_values_seq.dim() > 1 else new_values_seq

        with torch.amp.autocast("cuda", enabled=self.scaler is not None):
            loss = ppo_loss_with_value(
                new_log_probs, old_log_probs, advantages,
                new_values, returns,
                epsilon=self.clip_range, vf_coef=self.vf_coef,
            )
        return loss

    def _batch_log_probs(self, model, input_ids):
        was_training = model.training
        model.eval()
        mask = model.generate_causal_mask(input_ids.size(1), self.device)
        logits = model(input_ids, mask=mask)
        if was_training:
            model.train()
        log_probs = torch.log_softmax(logits[:, :-1], dim=-1)
        targets = input_ids[:, 1:]
        gathered = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return gathered.sum(-1)

    def eval_step(self, batch):
        if isinstance(batch, dict) and "prompt" in batch:
            input_ids = self._tensor(batch["prompt"])
        elif isinstance(batch, torch.Tensor):
            input_ids = batch.to(self.device)
        else:
            input_ids = self._tensor(batch)
        with torch.no_grad():
            responses = self.model.generate(
                input_ids, max_new_tokens=32, temperature=0.7, device=self.device, use_cache=True,
            )
            if self.reward_model is not None:
                return -self.reward_model(responses).mean()
        return torch.tensor(0.0, device=self.device)
