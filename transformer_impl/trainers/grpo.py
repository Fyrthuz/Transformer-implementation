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
        self.enable_tools = bool(getattr(self.stage_cfg, "enable_tools", False))
        self.max_tool_calls = int(getattr(self.stage_cfg, "max_tool_calls", 3))
        self.tool_pack = getattr(self.stage_cfg, "tool_pack", "cyber")
        self.tool_registry = None
        if self.enable_tools:
            from transformer_impl.agents import get_tool_pack
            self.tool_registry = get_tool_pack(self.tool_pack)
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
        verifiable_fns = (
            "math", "exact_match", "composite",
            "cyber", "cyber_agent", "cyber_cvss", "cyber_cidr", "cyber_ioc", "cyber_mitre_cwe", "cyber_rule",
        )
        if self.reward_fn in verifiable_fns and data and isinstance(data[0], dict):
            verifiable = [x for x in data if x.get("reference") is not None or x.get("answer_num")]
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
            references = batch.get("reference", [None] * B)
        elif isinstance(batch, torch.Tensor):
            prompts = batch.to(self.device)
            B = prompts.size(0)
            answers = [None] * B
            answer_nums = [None] * B
            tests_list = [None] * B
            references = [None] * B
        else:
            prompts = self._tensor(batch)
            B = prompts.size(0)
            answers = [None] * B
            answer_nums = [None] * B
            tests_list = [None] * B
            references = [None] * B

        all_responses = []
        all_loss_masks = []
        all_rewards = []
        all_ref_logps = []
        all_prompt_lens = []
        fmt_hits = 0
        pass_hits = 0
        total_comps = 0
        think_char_sum = 0
        tool_call_hits = 0
        valid_tool_hits = 0

        with torch.no_grad():
            for i in range(B):
                p_clean = self._strip_right_pad(prompts[i]).unsqueeze(0)
                p_len = p_clean.size(1)
                if self.enable_tools and self.tool_registry is not None:
                    responses, loss_masks, tc_cnt, vtc_cnt = self._generate_group_with_tools(p_clean)
                    tool_call_hits += tc_cnt
                    valid_tool_hits += vtc_cnt
                else:
                    responses = self._generate_group(p_clean)  # (group_size, T_gen)
                    loss_masks = None
                if isinstance(references, list) and references[i] is not None:
                    ref = references[i]
                elif self.reward_fn == "code" and isinstance(tests_list, list) and tests_list[i] is not None:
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

                ref_logps = self._completion_log_probs(self.ref_model, responses, p_len, loss_mask=loss_masks)
                all_responses.append(responses)
                all_loss_masks.append(loss_masks)
                all_rewards.append(reward)
                all_ref_logps.append(ref_logps)
                all_prompt_lens.append(p_len)

        all_policy_logps = []
        for i in range(B):
            all_policy_logps.append(
                self._completion_log_probs(self._unwrap_model(), all_responses[i], all_prompt_lens[i], loss_mask=all_loss_masks[i])
            )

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
            if self.enable_tools:
                stats["ToolCallRate"] = tool_call_hits / max(total_comps, 1)
                stats["ValidToolRate"] = valid_tool_hits / max(total_comps, 1)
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

    def _generate_group_with_tools(self, prompt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Multi-turn rollout executing `<tool_call>` via `self.tool_registry`.
        Returns (padded_seqs, loss_masks, tool_call_hits, valid_tool_hits) where
        loss_masks=1.0 strictly on model-generated tokens and 0.0 on prompt, pad, and `<tool_response>` tokens.
        """
        from transformer_impl.agents.protocol import TOOL_CALL_CLOSE, format_tool_response, parse_tool_calls

        base_m = self._unwrap_model()
        base_m.eval()
        eos_id = getattr(self.tokenizer, "eos_token_id", None) or self.pad_token_id
        max_ctx = min(2048, self.cfg.model.position.max_len)
        valid_names = set(self.tool_registry.list_names())
        per_turn_budget = max(16, self.max_gen_length // max(1, self.max_tool_calls))

        prompt_ids = prompt[0].tolist()
        seqs: list[list[int]] = []
        masks: list[list[float]] = []
        tc_hits = 0
        valid_hits = 0

        for _ in range(self.group_size):
            cur_ids = list(prompt_ids)
            cur_mask = [0.0] * len(prompt_ids)
            called_any = False
            all_valid = True
            for turn in range(self.max_tool_calls + 1):
                cond = cur_ids[-(max_ctx - 8):] if len(cur_ids) >= max_ctx else cur_ids
                inp = torch.tensor([cond], dtype=torch.long, device=self.device)
                budget = min(per_turn_budget, max(4, max_ctx - inp.size(1)))
                with torch.no_grad():
                    out = base_m.generate(
                        inp, max_new_tokens=budget, temperature=0.8, top_p=0.95,
                        eos_token_id=eos_id, device=self.device, use_cache=True,
                    )
                new_ids = out[0, inp.size(1):].tolist()
                if not new_ids:
                    break
                turn_text = self._decode(torch.tensor(new_ids))
                if TOOL_CALL_CLOSE in turn_text and turn < self.max_tool_calls:
                    end_idx = turn_text.index(TOOL_CALL_CLOSE) + len(TOOL_CALL_CLOSE)
                    trimmed = turn_text[:end_idx]
                    calls = parse_tool_calls(trimmed)
                    trimmed_ids = self.tokenizer.encode(trimmed) if self.tokenizer else new_ids
                    cur_ids.extend(trimmed_ids)
                    cur_mask.extend([1.0] * len(trimmed_ids))
                    if calls:
                        called_any = True
                        tc = calls[-1]
                        if tc["name"] not in valid_names:
                            all_valid = False
                        result = self.tool_registry.execute(tc["name"], tc["arguments"])
                        resp_text = "\n" + format_tool_response(tc["name"], result) + "\n"
                        resp_ids = self.tokenizer.encode(resp_text) if self.tokenizer else []
                        # Environment tokens are strictly masked out (0.0) from policy gradient!
                        cur_ids.extend(resp_ids)
                        cur_mask.extend([0.0] * len(resp_ids))
                        if len(cur_ids) >= max_ctx - 4:
                            break
                        continue
                cur_ids.extend(new_ids)
                cur_mask.extend([1.0] * len(new_ids))
                break

            if called_any:
                tc_hits += 1
                if all_valid:
                    valid_hits += 1
            seqs.append(cur_ids[:max_ctx])
            masks.append(cur_mask[:max_ctx])

        base_m.train()
        max_len = max(len(s) for s in seqs)
        pad_id = self.pad_token_id if self.pad_token_id is not None else 0
        padded_seqs = [s + [pad_id] * (max_len - len(s)) for s in seqs]
        padded_masks = [m + [0.0] * (max_len - len(m)) for m in masks]
        return (
            torch.tensor(padded_seqs, dtype=torch.long, device=self.device),
            torch.tensor(padded_masks, dtype=torch.float32, device=self.device),
            tc_hits,
            valid_hits,
        )

    def _completion_log_probs(self, model, input_ids, prompt_len: int, loss_mask: torch.Tensor | None = None):
        was_training = model.training
        model.eval()
        mask = model.generate_causal_mask(input_ids.size(1), self.device)
        with torch.amp.autocast("cuda", enabled=self.amp_enabled, dtype=self.amp_dtype):
            logits = model(input_ids, mask=mask)
        if was_training:
            model.train()
        if loss_mask is not None:
            log_probs = torch.log_softmax(logits[:, :-1].float(), dim=-1)
            targets = input_ids[:, 1:]
            gathered = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            m = loss_mask[:, 1:].to(device=gathered.device, dtype=gathered.dtype)
            denom = m.sum(dim=-1).clamp_min(1.0)
            return (gathered * m).sum(dim=-1) / denom
        start = max(0, prompt_len - 1)
        log_probs = torch.log_softmax(logits[:, start:-1].float(), dim=-1)
        targets = input_ids[:, start + 1:]
        gathered = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        # Normalize by completion length for stable GRPO updates
        return gathered.mean(-1)

    def eval_extra_metrics(self, test_data) -> dict[str, float]:
        if not test_data or not isinstance(test_data[0], dict) or self.tokenizer is None:
            return {}
        samples = [
            x for x in test_data
            if x.get("reference") is not None or x.get("answer_num")
        ][:self.eval_reasoning_samples]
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
                ref = item["reference"] if item.get("reference") is not None else item["answer_num"]
                r = float(self.verifier.verify(comp, reference=ref))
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
        ref = item.get("reference") if item.get("reference") is not None else item.get("answer_num", "")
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
