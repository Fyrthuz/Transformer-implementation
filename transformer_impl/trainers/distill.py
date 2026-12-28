"""White-Box Knowledge Distillation Trainer (`local`, `offline_logits`, `hf`)."""
import os
import torch
import torch.nn as nn

from .base import BaseTrainer
from transformer_impl.losses import kd_kl_loss, sparse_topk_kd_loss, hidden_distill_loss


class DistillTrainer(BaseTrainer):
    """Distills knowledge from a teacher model or cached top-K teacher logits into the student.

    Supported `distill.teacher_type` backends:
    - `local`: Frozen `Transformer` checkpoint from this repo (model compression or self-distillation).
    - `offline_logits`: Precomputed top-K teacher logits (`int32` indices + `float16` values) from disk/dataset.
    - `hf`: Optional HuggingFace `AutoModelForCausalLM` teacher (requires `transformers` installed).
    """

    def __init__(self, cfg, model, dataset_output, device):
        super().__init__(cfg, model, dataset_output, device)
        sc = self.stage_cfg
        self.teacher_type = getattr(sc, "teacher_type", "local")
        self.kd_mode = getattr(sc, "kd_mode", "forward_kl")
        self.temperature = float(getattr(sc, "temperature", 2.0))
        self.alpha = float(getattr(sc, "alpha", 0.5))
        self.top_k = int(getattr(sc, "top_k", 64))
        self.hidden_loss_coef = float(getattr(sc, "hidden_loss_coef", 0.0))
        self.hidden_loss_metric = getattr(sc, "hidden_loss_metric", "cosine")
        self.loss_on_response_only = bool(getattr(sc, "loss_on_response_only", True))
        self.teacher_num_loops = getattr(sc, "teacher_num_loops", None)
        self.offline_logits_path = getattr(sc, "offline_logits_path", None)

        self.teacher_model = None
        self.hidden_projector = None
        self._offline_train_data = None
        self._offline_test_data = None
        self.ce_eval_fn = nn.CrossEntropyLoss(ignore_index=-100)

        if self.teacher_type == "local":
            self.teacher_model = self._build_local_teacher()
            if self.hidden_loss_coef > 0.0:
                d_s = self.cfg.model.d_model
                d_t = self.teacher_model.cfg.model.d_model
                if d_s != d_t:
                    self.hidden_projector = nn.Linear(d_s, d_t, bias=False).to(self.device)
                    self.optimizer.add_param_group({"params": list(self.hidden_projector.parameters())})
        elif self.teacher_type == "offline_logits":
            self._load_offline_cache()
        elif self.teacher_type == "hf":
            self.teacher_model = self._build_hf_teacher()
        else:
            raise ValueError(
                f"Unknown distill.teacher_type: {self.teacher_type}. Expected 'local', 'offline_logits', or 'hf'."
            )

        print(
            f"  [Distill] backend={self.teacher_type} mode={self.kd_mode} "
            f"T={self.temperature} alpha={self.alpha} hidden_coef={self.hidden_loss_coef}"
        )

    def _build_local_teacher(self):
        from transformer_impl.config import config_from_yaml
        from transformer_impl.model import Transformer
        from transformer_impl.utils.checkpointing import load_checkpoint_with_adaptation

        sc = self.stage_cfg
        t_cfg_path = getattr(sc, "teacher_config", None)
        t_ckpt_path = getattr(sc, "teacher_model_path", None)
        t_cfg = config_from_yaml(t_cfg_path) if t_cfg_path else self.cfg
        teacher = Transformer(t_cfg, self.vocab_size).to(self.device)

        if t_ckpt_path and os.path.exists(t_ckpt_path):
            load_checkpoint_with_adaptation(t_ckpt_path, teacher, self.device)
            print(f"  [Distill] loaded local teacher checkpoint: {t_ckpt_path}")
        elif t_ckpt_path:
            raise FileNotFoundError(f"Teacher checkpoint not found: {t_ckpt_path}")
        else:
            # Self-distillation: detached copy of student's initial weights
            src = self._unwrap_model()
            state = {k: v.detach().clone() for k, v in src.state_dict().items()}
            teacher.load_state_dict(state, strict=True)
            print("  [Distill] initialized self-distillation teacher from student snapshot")

        for p in teacher.parameters():
            p.requires_grad = False
        if self.amp_enabled and self.amp_dtype == torch.bfloat16:
            teacher = teacher.to(dtype=torch.bfloat16)
        teacher.eval()
        return teacher

    def _build_hf_teacher(self):
        try:
            from transformers import AutoModelForCausalLM
        except ImportError as exc:
            raise ImportError(
                "teacher_type='hf' requires `transformers`. Install it with `uv pip install transformers` "
                "or use teacher_type='local' / 'offline_logits'."
            ) from exc

        model_id = getattr(self.stage_cfg, "teacher_hf_model", None)
        if not model_id:
            raise ValueError("distill.teacher_hf_model must be set when teacher_type='hf'.")
        dtype = self.amp_dtype if self.amp_enabled else torch.float32
        teacher = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(self.device)
        t_vocab = int(getattr(teacher.config, "vocab_size", -1))
        if t_vocab != self.vocab_size:
            raise ValueError(
                f"HF teacher vocab_size ({t_vocab}) does not match student vocab_size ({self.vocab_size}). "
                "Use matching tokenizer_path (HFTokenizerWrapper) or black-box distill_data."
            )
        for p in teacher.parameters():
            p.requires_grad = False
        teacher.eval()
        print(f"  [Distill] loaded HF teacher: {model_id} (vocab={t_vocab})")
        return teacher

    def _load_offline_cache(self):
        if not self.offline_logits_path:
            return
        if not os.path.exists(self.offline_logits_path):
            raise FileNotFoundError(f"Offline teacher logits cache not found: {self.offline_logits_path}")
        cached = torch.load(self.offline_logits_path, map_location="cpu", weights_only=False)
        self._offline_train_data = cached.get("train", [])
        self._offline_test_data = cached.get("test", []) or self._offline_train_data[: min(16, len(self._offline_train_data))]
        print(
            f"  [Distill] loaded offline top-K logits cache: {self.offline_logits_path} "
            f"(train={len(self._offline_train_data)}, test={len(self._offline_test_data)}, top_k={cached.get('top_k')})"
        )

    def _get_train_data(self):
        if self._offline_train_data is not None:
            return self._offline_train_data
        return self.dataset_output.train_data

    def _get_test_data(self):
        if self._offline_test_data is not None:
            return self._offline_test_data
        return self.dataset_output.test_data

    def _extract_inputs_targets(self, batch):
        if isinstance(batch, dict):
            raw_ids = batch.get("input_ids", batch.get("text"))
            input_ids = raw_ids.to(self.device) if isinstance(raw_ids, torch.Tensor) else self._tensor(raw_ids)
            labels = batch.get("labels")
            if labels is not None and self.loss_on_response_only:
                labels = labels.to(self.device) if isinstance(labels, torch.Tensor) else self._tensor(labels)
            else:
                labels = None
        else:
            input_ids = batch.to(self.device) if isinstance(batch, torch.Tensor) else self._tensor(batch)
            labels = None

        if labels is not None:
            targets = labels[:, 1:].contiguous()
        else:
            targets = input_ids[:, 1:].contiguous().clone()
            targets[targets == self.pad_token_id] = -100
        return input_ids, targets

    def train_step(self, batch):
        input_ids, targets = self._extract_inputs_targets(batch)
        base_m = self._unwrap_model()
        mask = base_m.generate_causal_mask(input_ids.size(1), self.device)
        need_hidden = self.hidden_loss_coef > 0.0 and self.teacher_type == "local"

        with torch.amp.autocast("cuda", enabled=self.amp_enabled, dtype=self.amp_dtype):
            if need_hidden:
                s_hidden = base_m.forward_hidden(input_ids, mask=mask)
                s_logits = base_m.output_layer(s_hidden)
            else:
                s_hidden = None
                s_logits = self.model(input_ids, mask=mask)

            shift_s_logits = s_logits[:, :-1, :].contiguous()
            hidden_loss = torch.zeros((), device=self.device, dtype=torch.float32)

            if self.teacher_type == "offline_logits":
                if not isinstance(batch, dict) or "teacher_topk_ids" not in batch or "teacher_topk_vals" not in batch:
                    raise ValueError(
                        "offline_logits mode requires 'teacher_topk_ids' and 'teacher_topk_vals' in each batch item."
                    )
                topk_ids = batch["teacher_topk_ids"].to(self.device)
                topk_vals = batch["teacher_topk_vals"].to(self.device)
                # Accept either (B, T, K) or pre-shifted (B, T-1, K)
                seq_t = shift_s_logits.size(1)
                if topk_ids.size(1) == input_ids.size(1):
                    topk_ids = topk_ids[:, :-1, :]
                    topk_vals = topk_vals[:, :-1, :]
                elif topk_ids.size(1) > seq_t:
                    topk_ids = topk_ids[:, :seq_t, :]
                    topk_vals = topk_vals[:, :seq_t, :]
                loss, metrics = sparse_topk_kd_loss(
                    shift_s_logits,
                    topk_ids,
                    topk_vals,
                    targets=targets,
                    temperature=self.temperature,
                    alpha=self.alpha,
                    mode=self.kd_mode,
                    ignore_index=-100,
                    return_metrics=True,
                )
            elif self.teacher_type == "local":
                with torch.no_grad():
                    t_mask = self.teacher_model.generate_causal_mask(input_ids.size(1), self.device)
                    if need_hidden:
                        t_hidden = self.teacher_model.forward_hidden(
                            input_ids, mask=t_mask, num_loops=self.teacher_num_loops
                        )
                        t_logits = self.teacher_model.output_layer(t_hidden)
                    else:
                        t_hidden = None
                        t_logits = self.teacher_model(
                            input_ids, mask=t_mask, num_loops=self.teacher_num_loops
                        )
                shift_t_logits = t_logits[:, :-1, :].contiguous()
                loss, metrics = kd_kl_loss(
                    shift_s_logits,
                    shift_t_logits,
                    targets=targets,
                    temperature=self.temperature,
                    alpha=self.alpha,
                    mode=self.kd_mode,
                    ignore_index=-100,
                    return_metrics=True,
                )
                if need_hidden and t_hidden is not None:
                    h_mask = (targets != -100)
                    hidden_loss = hidden_distill_loss(
                        s_hidden[:, :-1, :],
                        t_hidden[:, :-1, :],
                        projector=self.hidden_projector,
                        metric=self.hidden_loss_metric,
                        mask=h_mask,
                    )
                    loss = loss + self.hidden_loss_coef * hidden_loss
            else:  # hf
                with torch.no_grad():
                    attn_mask = (input_ids != self.pad_token_id).long()
                    t_out = self.teacher_model(input_ids=input_ids, attention_mask=attn_mask)
                    shift_t_logits = t_out.logits[:, :-1, :].contiguous()
                loss, metrics = kd_kl_loss(
                    shift_s_logits,
                    shift_t_logits,
                    targets=targets,
                    temperature=self.temperature,
                    alpha=self.alpha,
                    mode=self.kd_mode,
                    ignore_index=-100,
                    return_metrics=True,
                )

            aux = base_m.auxiliary_losses()
            if aux:
                loss = loss + self.cfg.training.loss.moe_load_balance_coef * sum(aux)

        if self.logger and (self.global_step % max(1, self.log_interval) == 0):
            self.logger.log_scalar("Distill/TotalLoss", float(loss.detach().item()), self.global_step)
            self.logger.log_scalar("Distill/KDLoss", metrics["kd_loss"], self.global_step)
            self.logger.log_scalar("Distill/CELoss", metrics["ce_loss"], self.global_step)
            self.logger.log_scalar("Distill/Top1Agreement", metrics["top1_agreement"], self.global_step)
            if self.hidden_loss_coef > 0.0:
                self.logger.log_scalar("Distill/HiddenLoss", float(hidden_loss.detach().item()), self.global_step)
        return loss

    def eval_step(self, batch):
        input_ids, targets = self._extract_inputs_targets(batch)
        base_m = self._unwrap_model()
        mask = base_m.generate_causal_mask(input_ids.size(1), self.device)
        with torch.amp.autocast("cuda", enabled=self.amp_enabled, dtype=self.amp_dtype):
            logits = self.model(input_ids, mask=mask)
            shift_logits = logits[:, :-1, :].contiguous()
            if (targets != -100).any():
                return self.ce_eval_fn(shift_logits.reshape(-1, self.vocab_size), targets.reshape(-1))
            return shift_logits.sum() * 0.0
