import os
import math
import time
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from transformer_impl.utils.lr_scheduler import get_scheduler
from transformer_impl.utils.checkpointing import save_checkpoint, resume_training
from transformer_impl.utils.logging import Logger


class BaseTrainer:
    def __init__(self, cfg, model, dataset_output, device):
        self.cfg = cfg
        self.device = torch.device(device) if isinstance(device, str) else device
        self.dataset_output = dataset_output
        self.pad_token_id = dataset_output.pad_token_id
        self.vocab_size = dataset_output.vocab_size
        self.tokenizer = dataset_output.tokenizer

        # Apply PEFT (LoRA / DoRA / QLoRA) if enabled in config
        peft_cfg = getattr(cfg, "peft", None)
        self.peft_enabled = bool(peft_cfg and getattr(peft_cfg, "enabled", False))
        if self.peft_enabled:
            from transformer_impl.peft import apply_peft
            model = apply_peft(model, peft_cfg)

        self.model = model.to(self.device)
        self._raw_model = self.model

        # Enable TF32 Tensor Cores for fp32 matmuls on Ampere/Hopper/Blackwell GPUs
        if self.device.type == 'cuda' and getattr(cfg.training, 'tf32', True):
            torch.set_float32_matmul_precision('high')
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        params_for_opt = trainable_params if trainable_params else list(self.model.parameters())
        use_fused = bool(
            getattr(cfg.training, 'fused_adamw', True)
            and self.device.type == 'cuda'
            and all(p.is_cuda for p in params_for_opt)
        )
        try:
            self.optimizer = torch.optim.AdamW(
                params_for_opt,
                lr=cfg.training.learning_rate,
                weight_decay=cfg.training.weight_decay,
                fused=use_fused,
            )
        except Exception:
            self.optimizer = torch.optim.AdamW(
                params_for_opt,
                lr=cfg.training.learning_rate,
                weight_decay=cfg.training.weight_decay,
            )

        # Distributed support (DDP / FSDP when launched under torchrun)
        dist_cfg = getattr(cfg, "distributed", None)
        dist_strategy = getattr(dist_cfg, "strategy", "none") if dist_cfg else "none"
        from transformer_impl.distributed import init_distributed, wrap_model_ddp, wrap_model_fsdp
        self.dist_ctx = init_distributed(strategy=dist_strategy)
        if self.dist_ctx.enabled:
            if dist_strategy == "fsdp":
                self.model = wrap_model_fsdp(self.model, self.dist_ctx, mixed_precision=getattr(cfg.training, "mixed_precision", None))
            elif dist_strategy == "ddp":
                self.model = wrap_model_ddp(self.model, self.dist_ctx)

        self.stage_cfg = self._get_stage_cfg()
        self.accum_steps = self._resolve('gradient_accumulation_steps', 1)
        self.mixed_precision = self._resolve('mixed_precision', None)
        self.warmup_steps = self._resolve('warmup_steps', 0)
        self.max_steps = self._resolve('max_steps', 100000)
        self.save_steps = self._resolve('save_steps', 0)
        self.eval_steps = self._resolve('eval_steps', 0)
        self.log_type = self._resolve('logging', 'tensorboard')
        self.log_interval = self._resolve('log_interval', 10)
        self.save_total_limit = self._resolve('save_total_limit', 3)
        self.num_workers = int(getattr(cfg.training, 'num_workers', 0))
        self.pin_memory = bool(getattr(cfg.training, 'pin_memory', True) and self.device.type == 'cuda')
        self.compile_enabled = bool(getattr(cfg.training, 'compile_model', False) and self.device.type == 'cuda' and not self.dist_ctx.enabled)

        self.logger = Logger(log_dir=f'runs/{cfg.name}', name=cfg.name, log_type=self.log_type)
        self.amp_enabled = bool(self.mixed_precision and self.device.type == 'cuda')
        self.amp_dtype = torch.bfloat16 if self.mixed_precision == 'bf16' else torch.float16
        # GradScaler is only needed for fp16, never for bf16
        self.scaler = torch.amp.GradScaler('cuda') if (self.mixed_precision == 'fp16' and self.device.type == 'cuda') else None

        self.ckpt_dir = f'runs/{cfg.name}/checkpoints'
        os.makedirs(self.ckpt_dir, exist_ok=True)

        # Auto token-budget / epoch scaling calculator
        self.budget_info = None
        if getattr(self.stage_cfg, 'auto_budget', False):
            from transformer_impl.utils.scaling import compute_training_budget
            self.budget_info = compute_training_budget(
                self._unwrap_model(),
                dataset_output,
                batch_size=cfg.training.batch_size,
                accum_steps=self.accum_steps,
                max_seq_len=cfg.dataset.max_seq_len,
                tokens_per_param=getattr(self.stage_cfg, 'tokens_per_param', None),
                target_epochs=getattr(self.stage_cfg, 'target_epochs', None),
                default_max_steps=self.max_steps,
                max_epochs_warning=getattr(self.stage_cfg, 'max_epochs_warning', 4.0),
            )
            self.max_steps = self.budget_info['recommended_steps']
            self.warmup_steps = self.budget_info['recommended_warmup_steps']
            print(
                f"  [AutoBudget] total={self.budget_info['total_params']/1e6:.2f}M "
                f"active={self.budget_info['active_params']/1e6:.2f}M "
                f"ds_tokens={self.budget_info['dataset_tokens']:,} "
                f"steps={self.max_steps} warmup={self.warmup_steps} "
                f"epochs={self.budget_info['effective_epochs']:.2f} "
                f"tok/active_param={self.budget_info['tokens_per_active_param']:.2f}"
            )
            for w in self.budget_info['warnings']:
                print(f"  [AutoBudget WARNING] {w}")
            for k in ('total_params', 'active_params', 'compute_equiv_params', 'dataset_tokens',
                      'target_tokens', 'recommended_steps', 'effective_epochs', 'tokens_per_active_param'):
                self.logger.log_scalar(f'Scaling/{k}', self.budget_info[k], 0)

        # Optional torch.compile after optimizer/budget setup (checkpoints still use _unwrap_model())
        if self.compile_enabled:
            print("  Compiling model with torch.compile(mode='default')...")
            self.model = torch.compile(self.model, mode="default")

        self.scheduler = get_scheduler(
            cfg.training.scheduler, self.optimizer,
            self.warmup_steps, self.max_steps,
        )

        self.global_step = 0
        self.epoch = 0
        self.best_metric = float('inf')

        self._print_config()

    def _unwrap_model(self):
        m = self.model
        if hasattr(m, 'module'):
            m = m.module
        if hasattr(m, '_orig_mod'):
            m = m._orig_mod
        return m

    def _get_stage_cfg(self):
        for key in ['pretrain', 'sft', 'distill', 'dpo', 'ppo', 'grpo']:
            sc = getattr(self.cfg, key, None)
            if sc and getattr(sc, 'enabled', False):
                return sc
        return self.cfg.training

    def _resolve(self, name, default):
        train_val = getattr(self.cfg.training, name, None)
        stage_val = getattr(self.stage_cfg, name, None)
        if stage_val is not None and hasattr(self.stage_cfg, '__dataclass_fields__'):
            field = self.stage_cfg.__dataclass_fields__.get(name)
            if field is not None and stage_val == field.default:
                return train_val if train_val is not None else default
        return stage_val if stage_val is not None else (train_val if train_val is not None else default)

    def _print_config(self):
        print(f"Model params: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Vocab size: {self.vocab_size}")
        if self.accum_steps > 1:
            print(f"Gradient accumulation: {self.accum_steps} steps")
        if self.scaler:
            print(f"Mixed precision: {self.mixed_precision}")

    def _make_loader(self, data, shuffle=True):
        sampler = None
        if getattr(self, "dist_ctx", None) and self.dist_ctx.enabled and len(data) > 0:
            from torch.utils.data.distributed import DistributedSampler
            sampler = DistributedSampler(data, num_replicas=self.dist_ctx.world_size, rank=self.dist_ctx.rank, shuffle=shuffle)
            shuffle = False
        kwargs = dict(
            batch_size=self.cfg.training.batch_size,
            shuffle=shuffle,
            sampler=sampler,
            collate_fn=self._collate_batch,
            pin_memory=getattr(self, 'pin_memory', False),
        )
        nw = getattr(self, 'num_workers', 0)
        if nw > 0:
            kwargs['num_workers'] = nw
            kwargs['persistent_workers'] = True
        return DataLoader(data, **kwargs)

    def _collate_batch(self, batch):
        if not batch:
            return batch
        if isinstance(batch[0], dict):
            result = {}
            for key in batch[0]:
                values = [item[key] for item in batch]
                if isinstance(values[0], torch.Tensor):
                    if all(v.shape == values[0].shape for v in values):
                        result[key] = torch.stack(values)
                    elif values[0].ndim == 1:
                        max_len = max(v.size(0) for v in values)
                        pad_val = -100 if key == 'labels' else (0 if key in ('teacher_topk_ids', 'teacher_topk_vals') else self.pad_token_id)
                        padded = []
                        for v in values:
                            if v.size(0) < max_len:
                                pad_t = torch.full((max_len - v.size(0),), pad_val, dtype=v.dtype)
                                v = torch.cat([v, pad_t], dim=0)
                            padded.append(v)
                        result[key] = torch.stack(padded)
                    elif values[0].ndim == 2:
                        max_t = max(v.size(0) for v in values)
                        k_dim = values[0].size(1)
                        pad_val = 0
                        padded = []
                        for v in values:
                            if v.size(0) < max_t:
                                pad_t = torch.full((max_t - v.size(0), k_dim), pad_val, dtype=v.dtype)
                                v = torch.cat([v, pad_t], dim=0)
                            padded.append(v)
                        result[key] = torch.stack(padded)
                    else:
                        result[key] = values
                elif isinstance(values[0], (list, tuple)) and values[0] and isinstance(values[0][0], (list, tuple)):
                    # Nested 2D list such as (T, K) top-K logits/indices
                    max_t = max(len(v) for v in values)
                    k_dim = len(values[0][0])
                    dtype = torch.float32 if key == 'teacher_topk_vals' else torch.long
                    padded = []
                    for v in values:
                        rows = [list(r) for r in v[:max_t]]
                        if len(rows) < max_t:
                            rows.extend([[0] * k_dim for _ in range(max_t - len(rows))])
                        padded.append(rows)
                    result[key] = torch.tensor(padded, dtype=dtype)
                elif isinstance(values[0], (list, tuple)):
                    max_len = max(len(v) for v in values)
                    pad_val = -100 if key == 'labels' else self.pad_token_id
                    padded = []
                    for v in values:
                        v_list = list(v[:max_len])
                        if len(v_list) < max_len:
                            v_list = v_list + [pad_val] * (max_len - len(v_list))
                        padded.append(v_list)
                    result[key] = torch.tensor(padded, dtype=torch.long)
                else:
                    result[key] = list(values)
            return result
        if isinstance(batch[0], torch.Tensor):
            return torch.stack(batch)
        return torch.tensor(batch, dtype=torch.long)

    def train_step(self, batch):
        raise NotImplementedError

    def eval_step(self, batch):
        raise NotImplementedError

    def generate_sample(self):
        return None

    def train(self):
        self.model.train()
        self.optimizer.zero_grad()

        train_data = self._get_train_data()
        test_data = self._get_test_data()
        train_loader = self._make_loader(train_data, shuffle=True)

        pbar = tqdm(total=self.max_steps, desc="Training", unit="step")
        window_loss_sum = 0.0
        window_batches = 0
        train_batches = 0
        step_start = time.time()

        while self.global_step < self.max_steps:
            for batch in train_loader:
                if self.global_step >= self.max_steps:
                    break

                loss = self.train_step(batch)
                loss = loss / self.accum_steps

                if self.scaler:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                window_loss_sum += loss.item() * self.accum_steps
                window_batches += 1
                train_batches += 1

                # Track throughput (total & non-pad useful tokens)
                if isinstance(batch, dict):
                    tok_t = batch.get('input_ids', batch.get('text'))
                    if torch.is_tensor(tok_t):
                        step_total_toks = tok_t.numel()
                        step_useful_toks = int((tok_t != self.pad_token_id).sum().item())
                    else:
                        step_total_toks = 0
                        step_useful_toks = 0
                elif torch.is_tensor(batch):
                    step_total_toks = batch.numel()
                    step_useful_toks = int((batch != self.pad_token_id).sum().item())
                else:
                    step_total_toks = 0
                    step_useful_toks = 0
                accum_total_toks = locals().get('accum_total_toks', 0) + step_total_toks
                accum_useful_toks = locals().get('accum_useful_toks', 0) + step_useful_toks

                if (train_batches % self.accum_steps) == 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.training.grad_clip)

                    if self.scaler:
                        self.scaler.unscale_(self.optimizer)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()
                    base_model = self._unwrap_model()
                    if hasattr(base_model, 'update_moe_biases'):
                        base_model.update_moe_biases()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.scheduler.step()

                    self.global_step += 1
                    pbar.update(1)

                    step_time = max(time.time() - step_start, 1e-6)
                    tok_per_s = accum_total_toks / step_time
                    useful_tok_per_s = accum_useful_toks / step_time
                    accum_total_toks = 0
                    accum_useful_toks = 0
                    avg_loss = window_loss_sum / max(window_batches, 1)
                    current_lr = self.scheduler.get_last_lr()[0]
                    pbar.set_postfix(
                        loss=f"{avg_loss:.4f}",
                        lr=f"{current_lr:.2e}",
                        grad=f"{grad_norm:.2f}",
                        tok_s=f"{useful_tok_per_s:.0f}",
                    )
                    step_start = time.time()

                    if self.global_step % self.log_interval == 0:
                        self.logger.log_scalar('Train/Loss', avg_loss, self.global_step)
                        window_loss_sum = 0.0
                        window_batches = 0
                        self.logger.log_scalar('Train/LR', current_lr, self.global_step)
                        self.logger.log_scalar('Train/GradNorm', grad_norm, self.global_step)
                        self.logger.log_scalar('Train/StepTime_ms', step_time * 1000, self.global_step)
                        self.logger.log_scalar('Train/TokensPerSec', tok_per_s, self.global_step)
                        self.logger.log_scalar('Train/UsefulTokensPerSec', useful_tok_per_s, self.global_step)
                        self.logger.log_scalar('Params/Total', sum(p.numel() for p in base_model.parameters()), self.global_step)
                        base_m = base_model
                        if hasattr(base_m, 'get_moe_stats'):
                            for k, v in base_m.get_moe_stats().items():
                                self.logger.log_scalar(f'MoE/{k}', v, self.global_step)
                        if hasattr(base_m, 'get_looped_stats'):
                            for k, v in base_m.get_looped_stats().items():
                                self.logger.log_scalar(f'Looped/{k}', v, self.global_step)
                        if self.device.type == 'cuda':
                            self.logger.log_scalar('GPU/Memory_allocated_GB',
                                torch.cuda.memory_allocated(self.device) / 1024**3, self.global_step)
                            self.logger.log_scalar('GPU/Memory_reserved_GB',
                                torch.cuda.memory_reserved(self.device) / 1024**3, self.global_step)
                        self.logger.flush()

                    if self.global_step % (self.log_interval * 10) == 0:
                        self.logger.log_gradient_histograms(self.model, self.global_step)
                        self.logger.flush()

                    if self.save_steps and self.global_step % self.save_steps == 0:
                        self._save_checkpoint()

                    if self.eval_steps and self.global_step % self.eval_steps == 0:
                        self._evaluate(test_data)

            self.epoch += 1

        pbar.close()
        self._evaluate(test_data)
        self._save_checkpoint(final=True)
        self.logger.close()

    def eval_extra_metrics(self, test_data) -> dict[str, float]:
        return {}

    def _evaluate(self, test_data):
        self.model.eval()
        loader = self._make_loader(test_data, shuffle=False)
        total_loss = 0
        n_batches = 0
        with torch.no_grad():
            for batch in loader:
                loss = self.eval_step(batch)
                total_loss += loss.item()
                n_batches += 1
        avg = total_loss / max(n_batches, 1)
        ppl = math.exp(min(avg, 50)) if avg < 50 else float('inf')
        self.logger.log_scalar('Eval/Loss', avg, self.global_step)
        self.logger.log_scalar('Eval/Perplexity', ppl, self.global_step)

        extra = self.eval_extra_metrics(test_data)
        extra_str = ""
        if extra:
            for k, v in extra.items():
                self.logger.log_scalar(f'Eval/{k}', v, self.global_step)
            extra_str = " | " + ", ".join(f"{k}={v:.3f}" for k, v in extra.items())

        print(f"\n  Eval [{self.global_step}] — Loss: {avg:.4f}, PPL: {ppl:.2f}{extra_str}")

        sample_text = self.generate_sample()
        if sample_text:
            self.logger.log_text('Samples/Generated', sample_text, self.global_step)
        self.logger.flush()

        if avg < self.best_metric:
            self.best_metric = avg
            best_path = os.path.join(self.ckpt_dir, 'best_model.pt')
            torch.save({
                'model_state_dict': self._unwrap_model().state_dict(),
                'global_step': self.global_step,
                'eval_loss': avg,
                'eval_ppl': ppl,
                'extra_metrics': extra,
            }, best_path)
            print(f"  --> New best model! Loss: {avg:.4f}, PPL: {ppl:.2f}")

        self.model.train()

    def _save_checkpoint(self, final=False):
        prefix = 'final' if final else f'step{self.global_step}'
        path = os.path.join(self.ckpt_dir, f'{prefix}.pt')
        save_checkpoint(
            path, self._unwrap_model(), self.optimizer, self.scheduler,
            self.epoch, self.global_step,
        )
        if getattr(self, "peft_enabled", False):
            from transformer_impl.peft import save_peft_adapter
            adapter_path = os.path.join(self.ckpt_dir, f'{prefix}_adapter.pt')
            save_peft_adapter(self._unwrap_model(), adapter_path)
        if not final:
            ckpts = sorted([f for f in os.listdir(self.ckpt_dir) if f.startswith('step') and f.endswith('.pt')])
            while len(ckpts) > self.save_total_limit:
                os.remove(os.path.join(self.ckpt_dir, ckpts.pop(0)))
            print(f"\n  --> Saved checkpoint at step {self.global_step}")

    def _get_train_data(self):
        return self.dataset_output.train_data

    def _get_test_data(self):
        return self.dataset_output.test_data

    def _tensor(self, data, dtype=torch.long):
        if isinstance(data, torch.Tensor):
            return data.to(dtype=dtype, device=self.device, non_blocking=True)
        return torch.tensor(data, dtype=dtype, device=self.device)

    def cleanup(self):
        if self.logger:
            self.logger.flush()
            self.logger.close()
        self.optimizer = None
        self.scheduler = None
        self.scaler = None
        self.logger = None
        if hasattr(self, 'ref_model'):
            del self.ref_model
        if hasattr(self, 'teacher_model') and self.teacher_model is not None:
            del self.teacher_model
        if hasattr(self, 'hidden_projector') and self.hidden_projector is not None:
            del self.hidden_projector
        self.model = self.model.cpu()
        torch.cuda.empty_cache()

    def _log_probs(self, model, input_ids, labels=None):
        was_training = model.training
        model.eval()
        with torch.no_grad():
            mask = model.generate_causal_mask(input_ids.size(1), self.device)
            logits = model(input_ids, mask=mask)
            log_probs = torch.log_softmax(logits, dim=-1)
        if was_training:
            model.train()
        if labels is not None:
            return log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        return log_probs
