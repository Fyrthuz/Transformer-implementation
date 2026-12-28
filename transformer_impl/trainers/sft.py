import torch
import torch.nn as nn
from .base import BaseTrainer


class SFTTrainer(BaseTrainer):
    def __init__(self, cfg, model, dataset_output, device):
        super().__init__(cfg, model, dataset_output, device)
        self.loss_on_response_only = getattr(self.stage_cfg, 'loss_on_response_only', True)
        smoothing = getattr(self.stage_cfg, 'label_smoothing', getattr(cfg.training.loss, 'label_smoothing', 0.0))
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=smoothing)

    def _get_labels(self, batch):
        if isinstance(batch, dict) and batch.get('labels') is not None:
            return batch['labels'].to(self.device)
        return None

    def _compute_ce_loss(self, logits, input_ids, labels):
        # Proper causal next-token shift: logits[:, t] predicts target[:, t + 1]
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            return self.loss_fn(shift_logits.reshape(-1, self.vocab_size), shift_labels.reshape(-1))
        targets = input_ids[:, 1:].contiguous()
        return self.loss_fn(logits[:, :-1, :].reshape(-1, self.vocab_size), targets.reshape(-1))

    def train_step(self, batch):
        if isinstance(batch, dict):
            input_ids = batch['input_ids'].to(self.device)
        elif isinstance(batch, torch.Tensor):
            input_ids = batch.to(self.device)
        else:
            input_ids = torch.tensor(batch, device=self.device)

        labels = self._get_labels(batch)
        base_m = self._unwrap_model()
        mask = base_m.generate_causal_mask(input_ids.size(1), self.device)

        with torch.amp.autocast('cuda', enabled=self.amp_enabled, dtype=self.amp_dtype):
            if getattr(base_m, 'mtp_head', None) is not None and labels is None:
                logits, mtp_loss = base_m.forward_with_mtp(input_ids, mask=mask, loss_fn=self.loss_fn)
                loss = self.loss_fn(logits.reshape(-1, self.vocab_size), input_ids[:, 1:].reshape(-1)) + mtp_loss
            elif getattr(base_m, 'mtp_head', None) is not None and input_ids.size(1) >= 4:
                hidden = base_m.forward_hidden(input_ids, mask=mask)
                logits = base_m.output_layer(hidden)
                loss = self._compute_ce_loss(logits, input_ids, labels)
                mtp_loss = base_m.mtp_head.compute_mtp_loss(
                    hidden[:, :-1], input_ids, base_m.embedding.token_embedding, base_m.output_layer,
                    loss_fn=nn.CrossEntropyLoss(ignore_index=self.pad_token_id),
                    mask_fn=base_m.generate_causal_mask,
                )
                loss = loss + mtp_loss
            else:
                logits = self.model(input_ids, mask=mask)
                loss = self._compute_ce_loss(logits, input_ids, labels)

            aux = base_m.auxiliary_losses()
            if aux:
                loss = loss + self.cfg.training.loss.moe_load_balance_coef * sum(aux)
        return loss

    def eval_step(self, batch):
        if isinstance(batch, dict):
            input_ids = batch['input_ids'].to(self.device, non_blocking=True)
        else:
            input_ids = batch.to(self.device, non_blocking=True)

        labels = self._get_labels(batch)
        mask = self._unwrap_model().generate_causal_mask(input_ids.size(1), self.device)
        with torch.amp.autocast('cuda', enabled=self.amp_enabled, dtype=self.amp_dtype):
            logits = self.model(input_ids, mask=mask)
            return self._compute_ce_loss(logits, input_ids, labels)

    def eval_extra_metrics(self, test_data) -> dict[str, float]:
        """If test items have reasoning ground truth (prompt_ids + answer_num), compute Pass@1 & FormatRate."""
        if not test_data or not isinstance(test_data[0], dict):
            return {}
        if 'prompt_ids' not in test_data[0] or 'answer_num' not in test_data[0] or self.tokenizer is None:
            return {}
        from transformer_impl.verifiers import MathVerifier, FormatVerifier
        math_v = MathVerifier()
        base_m = self._unwrap_model()
        eos_id = getattr(self.tokenizer, 'eos_token_id', self.pad_token_id)
        samples = [x for x in test_data if x.get('answer_num')][:20]
        if not samples:
            return {}

        passed = 0
        fmt_ok = 0
        with torch.no_grad():
            for item in samples:
                p_ids = item['prompt_ids']
                inp = torch.tensor([p_ids], dtype=torch.long, device=self.device)
                out = base_m.generate(
                    inp, max_new_tokens=96, temperature=0.0,
                    eos_token_id=eos_id, device=self.device, use_cache=True,
                )
                comp = self.tokenizer.decode(out[0, inp.size(1):].tolist())
                if math_v.verify(comp, item['answer_num']) >= 1.0:
                    passed += 1
                if "<think>" in comp and "</think>" in comp:
                    fmt_ok += 1
        return {
            "ReasoningPassAt1": passed / len(samples),
            "FormatRate": fmt_ok / len(samples),
        }

    def generate_sample(self):
        if self.tokenizer is None:
            return None
        test_data = self._get_test_data()
        base_m = self._unwrap_model()
        eos_id = getattr(self.tokenizer, 'eos_token_id', self.pad_token_id)
        if test_data and isinstance(test_data[0], dict) and 'question' in test_data[0]:
            parts = []
            chat_item = next((x for x in test_data if not x.get('answer_num')), None)
            math_item = next((x for x in test_data if x.get('answer_num')), None)
            selected = [x for x in (chat_item, math_item) if x is not None] or [test_data[0]]
            for item in selected:
                prompt = item['question']
                ref = item.get('answer_num', '')
                prompt_ids = torch.tensor([item['prompt_ids']], dtype=torch.long, device=self.device)
                with torch.no_grad():
                    output = base_m.generate(
                        prompt_ids, max_new_tokens=96, temperature=0.0,
                        eos_token_id=eos_id, device=self.device, use_cache=True,
                    )
                gen_text = self.tokenizer.decode(output[0, prompt_ids.size(1):].tolist())
                label = "Reasoning" if ref else "Chat"
                header = f"### {label}\n**Prompt**: {prompt}"
                if ref:
                    header += f"\n**Expected**: {ref}"
                parts.append(f"{header}\n**Generated**:\n{gen_text}")
            return "\n\n---\n\n".join(parts)

        prompt = "Instruction: Write a short sentence about AI.\nResponse:"
        prompt_ids = self._tensor(self.tokenizer.encode(prompt)[:64]).unsqueeze(0)
        with torch.no_grad():
            output = base_m.generate(
                prompt_ids, max_new_tokens=50, temperature=0.7,
                eos_token_id=eos_id, device=self.device, use_cache=True,
            )
        text = self.tokenizer.decode(output[0].tolist())
        return f"**Prompt**: {prompt}\n\n**Generated**: {text}"

    def _build_response_mask(self, input_ids):
        labels = input_ids.clone()
        labels[:, :-1] = -100
        return labels
