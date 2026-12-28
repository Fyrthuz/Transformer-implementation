import torch
from .base import BaseTrainer
from transformer_impl.losses import dpo_loss


class DPOTrainer(BaseTrainer):
    """Direct Preference Optimization (DPO) trainer with detached ref model,
    bf16 autocast, pad-masked sequence log-probabilities, and reward margin logging.
    """

    def __init__(self, cfg, model, dataset_output, device):
        super().__init__(cfg, model, dataset_output, device)
        self.beta = self.stage_cfg.beta
        self.average_log_prob = bool(getattr(self.stage_cfg, "average_log_prob", False))
        self.ref_model = self._build_reference_model()
        self._last_dpo_stats: dict[str, float] = {}

    def _build_reference_model(self):
        from transformer_impl.model import Transformer
        src = self._unwrap_model()
        ref_model = Transformer(self.cfg, self.vocab_size).to(self.device)
        state = {k: v.detach().clone() for k, v in src.state_dict().items()}
        ref_model.load_state_dict(state, strict=True)
        for param in ref_model.parameters():
            param.requires_grad = False
        if self.amp_enabled and self.amp_dtype == torch.bfloat16:
            ref_model = ref_model.to(dtype=torch.bfloat16)
        ref_model.eval()
        return ref_model

    def _get_train_data(self):
        return self.dataset_output.train_data

    def _compute_dpo_batch(self, batch):
        if isinstance(batch, dict):
            chosen_ids = batch["chosen"]
            rejected_ids = batch["rejected"]
        elif isinstance(batch, (list, tuple)):
            _prompt_ids, chosen_ids, rejected_ids = batch
        else:
            chosen_ids = rejected_ids = batch
        chosen = self._tensor(chosen_ids)
        rejected = self._tensor(rejected_ids)

        with torch.amp.autocast("cuda", enabled=self.amp_enabled, dtype=self.amp_dtype):
            policy_chosen_logps = self._batch_log_probs(self.model, chosen)
            policy_rejected_logps = self._batch_log_probs(self.model, rejected)

            with torch.no_grad():
                ref_chosen_logps = self._batch_log_probs(self.ref_model, chosen)
                ref_rejected_logps = self._batch_log_probs(self.ref_model, rejected)

            loss = dpo_loss(
                policy_chosen_logps,
                policy_rejected_logps,
                ref_chosen_logps,
                ref_rejected_logps,
                self.beta,
            )

        with torch.no_grad():
            chosen_rew = self.beta * (policy_chosen_logps.float() - ref_chosen_logps.float())
            rejected_rew = self.beta * (policy_rejected_logps.float() - ref_rejected_logps.float())
            margin = chosen_rew - rejected_rew
            acc = (margin > 0).float().mean().item()
            self._last_dpo_stats = {
                "ChosenReward": chosen_rew.mean().item(),
                "RejectedReward": rejected_rew.mean().item(),
                "RewardMargin": margin.mean().item(),
                "Accuracy": acc,
            }
        return loss

    def train_step(self, batch):
        loss = self._compute_dpo_batch(batch)
        if self.global_step % max(1, self.log_interval) == 0:
            for k, v in self._last_dpo_stats.items():
                self.logger.log_scalar(f"DPO/{k}", v, self.global_step)
        return loss

    def _batch_log_probs(self, model, input_ids):
        mask = model.generate_causal_mask(input_ids.size(1), self.device)
        logits = model(input_ids, mask=mask)
        log_probs = torch.log_softmax(logits[:, :-1].float(), dim=-1)
        targets = input_ids[:, 1:]
        tok_logps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        # Exclude padding tokens so length differences don't skew DPO rewards
        if self.pad_token_id is not None:
            valid = (targets != self.pad_token_id).float()
            tok_logps = tok_logps * valid
            if self.average_log_prob:
                return tok_logps.sum(-1) / valid.sum(-1).clamp_min(1.0)
        elif self.average_log_prob:
            return tok_logps.mean(-1)
        return tok_logps.sum(-1)

    def eval_step(self, batch):
        return self._compute_dpo_batch(batch)

    def eval_extra_metrics(self, test_data) -> dict[str, float]:
        if not test_data:
            return {}
        loader = self._make_loader(test_data[: min(64, len(test_data))], shuffle=False)
        totals = {"DPO_EvalMargin": 0.0, "DPO_EvalAcc": 0.0}
        n = 0
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            for batch in loader:
                self._compute_dpo_batch(batch)
                totals["DPO_EvalMargin"] += self._last_dpo_stats.get("RewardMargin", 0.0)
                totals["DPO_EvalAcc"] += self._last_dpo_stats.get("Accuracy", 0.0)
                n += 1
        if was_training:
            self.model.train()
        if n == 0:
            return {}
        return {k: v / n for k, v in totals.items()}
