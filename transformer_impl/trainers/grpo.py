import copy
import torch
from .base import BaseTrainer
from transformer_impl.losses import grpo_loss
from transformer_impl.verifiers import get_verifier


class GRPOTrainer(BaseTrainer):
    """Group Relative Policy Optimization (GRPO / Dr. GRPO) with reasoning metrics & TensorBoard logging."""

    def __init__(self, cfg, model, dataset_output, device):
        super().__init__(cfg, model, dataset_output, device)
        self.group_size = self.stage_cfg.group_size
        self.epsilon = self.stage_cfg.epsilon
        self.kl_coef = self.stage_cfg.kl_coef
        self.max_gen_length = self.stage_cfg.max_gen_length
        self.reward_fn = self.stage_cfg.reward_fn
        self.reward_fn_config = getattr(self.stage_cfg, "reward_fn_config", None)
        self.dr_grpo = getattr(self.stage_cfg, "dr_grpo", False)
        self.think_len_bonus = getattr(self.stage_cfg, "think_len_bonus", 0.0)
        self.eval_reasoning_samples = getattr(self.stage_cfg, "eval_reasoning_samples", 20)
        self.verifier = get_verifier(self.reward_fn, self.reward_fn_config)
        self.ref_model = self._build_reference_model()
        self._last_grpo_stats: dict[str, float] = {}

    def _build_reference_model(self):
        from transformer_impl.model import Transformer
        src = self._unwrap_model()
        ref_model = Transformer(self.cfg, self.vocab_size).to(self.device)
        # Detach state_dict copy avoids deepcopy failure when src carries non-leaf tensors (e.g. cached ACT ponder loss)
        state = {k: v.detach().clone() for k, v in src.state_dict().items()}
        ref_model.load_state_dict(state, strict=True)
        for param in ref_model.parameters():
            param.requires_grad = False
        if self.amp_enabled and self.amp_dtype == torch.bfloat16:
            ref_model = ref_model.to(dtype=torch.bfloat16)
        ref_model.eval()
        return ref_model

    def _get_train_data(self):
        data = self.dataset_output.train_data
        if self.reward_fn in ("math", "exact_match", "composite") and data and isinstance(data[0], dict):
            verifiable = [x for x in data if x.get("answer_num")]
            if verifiable:
                return verifiable
        return data

    def _strip_right_pad(self, seq: torch.Tensor) -> torch.Tensor:
        """Strip trailing pad_token_id from a 1D prompt tensor while keeping >=1 token."""
        non_pad = (seq != self.pad_token_id).nonzero(as_tuple=False).flatten()
        if non_pad.numel() == 0:
            return seq[:1]
        return seq[:int(non_pad[-1].item()) + 1]

    def train_step(self, batch):
        if isinstance(batch, dict):
            raw = batch.get("prompt_ids", batch.get("input_ids", batch.get("text")))
            prompts = raw.to(self.device) if isinstance(raw, torch.Tensor) else self._tensor(raw)
            B = prompts.size(0)
            answers = batch.get("answer", [None] * B)
            answer_nums = batch.get("answer_num", [None] * B)
            tests_list = batch.get("tests", [None] * B)
        elif isinstance(batch, torch.Tensor):
            prompts = batch.to(self.device)
            B = prompts.size(0)
            answers = [None] * B
            answer_nums = [None] * B
            tests_list = [None] * B
        else:
            prompts = self._tensor(batch)
            B = prompts.size(0)
            answers = [None] * B
            answer_nums = [None] * B
            tests_list = [None] * B

        all_responses = []
        all_rewards = []
        all_ref_logps = []
        all_prompt_lens = []
        fmt_hits = 0
        pass_hits = 0
        total_comps = 0
        think_char_sum = 0

        with torch.no_grad():
            for i in range(B):
                p_clean = self._strip_right_pad(prompts[i]).unsqueeze(0)
                p_len = p_clean.size(1)
                responses = self._generate_group(p_clean)  # (group_size, T_gen)
                if self.reward_fn == "code" and isinstance(tests_list, list) and tests_list[i] is not None:
                    ref = tests_list[i]
                elif isinstance(answer_nums, list) and answer_nums[i] is not None:
                    ref = answer_nums[i]
                elif isinstance(answers, list):
                    ref = answers[i]
                else:
                    ref = None

                reward, fh, ph, tc = self._compute_rewards(responses, prompt_len=p_len, reference=ref)
                fmt_hits += fh
                pass_hits += ph
                think_char_sum += tc
                total_comps += responses.size(0)

                ref_logps = self._completion_log_probs(self.ref_model, responses, p_len)
                all_responses.append(responses)
                all_rewards.append(reward)
                all_ref_logps.append(ref_logps)
                all_prompt_lens.append(p_len)

        all_policy_logps = []
        for i in range(B):
            all_policy_logps.append(self._completion_log_probs(self._unwrap_model(), all_responses[i], all_prompt_lens[i]))

        rewards_t = torch.stack(all_rewards)            # (B, group_size)
        policy_logps_t = torch.stack(all_policy_logps)  # (B, group_size)
        ref_logps_t = torch.stack(all_ref_logps)        # (B, group_size)

        with torch.amp.autocast("cuda", enabled=self.amp_enabled, dtype=self.amp_dtype):
            if self.dr_grpo:
                # Dr. GRPO: center advantages per group without dividing by std
                adv = rewards_t - rewards_t.mean(dim=-1, keepdim=True)
                ratio = torch.exp(torch.clamp(policy_logps_t - policy_logps_t.detach(), -20.0, 20.0))
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.epsilon, 1.0 + self.epsilon) * adv
                kl = torch.exp(torch.clamp(ref_logps_t - policy_logps_t, -20.0, 20.0)) - (ref_logps_t - policy_logps_t) - 1.0
                loss = -torch.min(surr1, surr2).mean() + self.kl_coef * kl.mean()
            else:
                loss = grpo_loss(
                    policy_logps_t, ref_logps_t, rewards_t,
                    epsilon=self.epsilon, kl_coef=self.kl_coef,
                )
            base_m = self._unwrap_model()
            aux = base_m.auxiliary_losses()
            if aux:
                loss = loss + self.cfg.training.loss.moe_load_balance_coef * sum(aux)

        # Log detailed GRPO-R1 metrics to TensorBoard
        with torch.no_grad():
            mean_kl = float((policy_logps_t - ref_logps_t).abs().mean().item())
            stats = {
                "MeanReward": float(rewards_t.mean().item()),
                "PassRate": pass_hits / max(total_comps, 1),
                "FormatRate": fmt_hits / max(total_comps, 1),
                "MeanThinkLen": think_char_sum / max(total_comps, 1),
                "KL": mean_kl,
            }
            self._last_grpo_stats = stats
            if self.logger and (self.global_step % max(1, self.log_interval) == 0):
                for k, v in stats.items():
                    self.logger.log_scalar(f"GRPO/{k}", v, self.global_step)
        return loss

    def _generate_group(self, prompt: torch.Tensor) -> torch.Tensor:
        """Expand prompt to group_size copies and sample diverse completions using KV-cache."""
        base_m = self._unwrap_model()
        base_m.eval()
        expanded = prompt.repeat(self.group_size, 1)
        eos_id = getattr(self.tokenizer, "eos_token_id", None) or self.pad_token_id
        with torch.no_grad():
            responses = base_m.generate(
                expanded,
                max_new_tokens=self.max_gen_length,
                temperature=0.8,
                top_p=0.95,
                eos_token_id=eos_id,
                device=self.device,
                use_cache=True,
            )
        base_m.train()
        return responses

    def _compute_rewards(self, responses: torch.Tensor, prompt_len: int = 0, reference=None) -> tuple[torch.Tensor, int, int, int]:
        B = responses.size(0)
        rewards = torch.zeros(B, device=self.device)
        fmt_hits = 0
        pass_hits = 0
        think_chars = 0
        for i in range(B):
            comp_ids = responses[i, prompt_len:] if prompt_len < responses.size(1) else responses[i]
            text = self._decode(comp_ids)
            score = float(self.verifier.verify(text, reference=reference))
            if self.think_len_bonus > 0.0 and "<think>" in text and "</think>" in text:
                t_start = text.index("<think>") + 7
                t_end = text.rindex("</think>")
                t_len = max(0, t_end - t_start)
                think_chars += t_len
                score += self.think_len_bonus * min(1.0, t_len / 200.0)
            elif "<think>" in text and "</think>" in text:
                t_start = text.index("<think>") + 7
                t_end = text.rindex("</think>")
                think_chars += max(0, t_end - t_start)
            if "<think>" in text and "</think>" in text:
                fmt_hits += 1
            if score >= 0.8:
                pass_hits += 1
            rewards[i] = score
        return rewards, fmt_hits, pass_hits, think_chars

    def _decode(self, token_ids):
        return self.dataset_output.tokenizer.decode(token_ids.tolist()) if self.dataset_output.tokenizer else ""

    def _completion_log_probs(self, model, input_ids, prompt_len: int):
        was_training = model.training
        model.eval()
        mask = model.generate_causal_mask(input_ids.size(1), self.device)
        with torch.amp.autocast("cuda", enabled=self.amp_enabled, dtype=self.amp_dtype):
            logits = model(input_ids, mask=mask)
        if was_training:
            model.train()
        start = max(0, prompt_len - 1)
        log_probs = torch.log_softmax(logits[:, start:-1].float(), dim=-1)
        targets = input_ids[:, start + 1:]
        gathered = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        # Normalize by completion length for stable GRPO updates
        return gathered.mean(-1)

    def eval_extra_metrics(self, test_data) -> dict[str, float]:
        if not test_data or not isinstance(test_data[0], dict) or self.tokenizer is None:
            return {}
        samples = [x for x in test_data if x.get("answer_num")][:self.eval_reasoning_samples]
        if not samples:
            return {}
        eos_id = getattr(self.tokenizer, "eos_token_id", None) or self.pad_token_id
        total_r = 0.0
        passed = 0
        fmt_ok = 0
        with torch.no_grad():
            for item in samples:
                p_list = item.get("prompt_ids") or item.get("input_ids") or item.get("text")
                inp = torch.tensor([p_list], dtype=torch.long, device=self.device)
                out = self.model.generate(
                    inp, max_new_tokens=self.max_gen_length, temperature=0.0,
                    eos_token_id=eos_id, device=self.device, use_cache=True,
                )
                comp = self._decode(out[0, inp.size(1):])
                r = float(self.verifier.verify(comp, reference=item["answer_num"]))
                total_r += r
                if r >= 0.8:
                    passed += 1
                if "<think>" in comp and "</think>" in comp:
                    fmt_ok += 1
        return {
            "GRPO_MeanReward": total_r / len(samples),
            "GRPO_PassRate": passed / len(samples),
            "GRPO_FormatRate": fmt_ok / len(samples),
        }

    def generate_sample(self):
        test_data = self._get_test_data()
        if not test_data or not isinstance(test_data[0], dict) or self.tokenizer is None:
            return None
        item = test_data[0]
        p_list = item.get("prompt_ids") or item.get("input_ids") or item.get("text")
        if not p_list:
            return None
        eos_id = getattr(self.tokenizer, "eos_token_id", None) or self.pad_token_id
        inp = torch.tensor([p_list], dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.model.generate(
                inp, max_new_tokens=self.max_gen_length, temperature=0.0,
                eos_token_id=eos_id, device=self.device, use_cache=True,
            )
        comp = self._decode(out[0, inp.size(1):])
        q = item.get("question", "")
        ref = item.get("answer_num", "")
        return f"**Question**: {q}\n**Expected**: {ref}\n**GRPO Output**:\n{comp}"

    def eval_step(self, batch):
        """Compute real held-out token NLL so TensorBoard tracks perplexity during GRPO."""
        import torch.nn.functional as F
        if isinstance(batch, dict):
            ids = batch.get("input_ids", batch.get("text"))
            labels = batch.get("labels")
        elif isinstance(batch, torch.Tensor):
            ids = batch
            labels = None
        else:
            return torch.tensor(0.0, device=self.device)
        if ids is None or not torch.is_tensor(ids) or ids.size(1) < 2:
            return torch.tensor(0.0, device=self.device)
        ids = ids.to(self.device, non_blocking=True)
        base_m = self._unwrap_model()
        mask = base_m.generate_causal_mask(ids.size(1), self.device)
        with torch.amp.autocast("cuda", enabled=self.amp_enabled, dtype=self.amp_dtype):
            logits = base_m(ids, mask=mask)
            shift_logits = logits[:, :-1, :].contiguous()
            if labels is not None and torch.is_tensor(labels):
                shift_targets = labels[:, 1:].to(self.device, non_blocking=True).contiguous()
                ignore_idx = -100
            else:
                shift_targets = ids[:, 1:].contiguous()
                ignore_idx = self.pad_token_id
            return F.cross_entropy(
                shift_logits.reshape(-1, self.vocab_size),
                shift_targets.reshape(-1),
                ignore_index=ignore_idx,
            )
