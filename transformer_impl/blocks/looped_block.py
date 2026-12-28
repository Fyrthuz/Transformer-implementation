import torch
import torch.nn as nn
import torch.nn.functional as F
from transformer_impl.config import ModelConfig, resolve_layer_model_config
from .transformer_block import TransformerBlock


class LoopedCore(nn.Module):
    """Weight-tied recurrent Transformer core (Universal / Recurrent-Depth / LoopedTransformer).

    Supports:
    - Heterogeneous hybrid layers via resolve_layer_model_config (e.g., Mamba-2 + MLA + DeepSeekMoE).
    - Input injection ('add', 'gated', 'none') of the initial prelude state x0 each iteration.
    - Optional learned step embeddings conditioned on loop iteration.
    - Three halting strategies:
        * 'fixed': execute exact num_loops (overridable at inference for test-time compute scaling).
        * 'act': Adaptive Computation Time with per-token halting probabilities + ponder_cost.
        * 'ponder': PonderNet geometric halting distribution with KL prior regularization.
    - Truncated BPTT (bptt_steps) to bound memory when looping deeply.
    - Per-(loop_step, core_layer) KV/state caching.
    """

    def __init__(self, config: ModelConfig, start_layer_idx: int = 0, total_layers: int = 1):
        super().__init__()
        self.cfg = config
        loop_cfg = config.looped
        self.num_loops = max(1, loop_cfg.num_loops)
        self.halting_type = loop_cfg.halting_type
        self.act_threshold = loop_cfg.act_threshold
        self.ponder_cost_coef = loop_cfg.ponder_cost_coef
        self.ponder_prior = loop_cfg.ponder_prior
        self.input_injection = loop_cfg.input_injection
        self.use_step_embedding = loop_cfg.step_embedding
        self.bptt_steps = loop_cfg.bptt_steps
        self.max_step_emb = max(self.num_loops * 2, 16)

        self.core_layers = nn.ModuleList([
            TransformerBlock(
                resolve_layer_model_config(config, start_layer_idx + i),
                layer_idx=start_layer_idx + i,
                num_layers=total_layers,
            )
            for i in range(max(1, loop_cfg.core_layers))
        ])

        if self.input_injection == "gated":
            self.inject_gate = nn.Linear(config.d_model * 2, config.d_model)
        else:
            self.inject_gate = None

        if self.use_step_embedding:
            self.step_emb = nn.Embedding(self.max_step_emb, config.d_model)
        else:
            self.step_emb = None

        if self.halting_type in ("act", "ponder"):
            self.halting_proj = nn.Linear(config.d_model, 1)
            nn.init.constant_(self.halting_proj.bias, -1.0)
        else:
            self.halting_proj = None

        self._ponder_loss = torch.tensor(0.0)
        self._last_avg_steps = float(self.num_loops)

    def _inject(self, h: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        if self.input_injection == "add":
            return h + x0
        if self.input_injection == "gated":
            if h.dim() == 4:
                g = torch.sigmoid(self.inject_gate(torch.cat([h, x0], dim=-1)))
            else:
                g = torch.sigmoid(self.inject_gate(torch.cat([h, x0], dim=-1)))
            return g * h + (1.0 - g) * x0
        return h

    def _apply_step_emb(self, h: torch.Tensor, step_idx: int) -> torch.Tensor:
        if self.step_emb is None:
            return h
        idx = torch.tensor(min(step_idx, self.max_step_emb - 1), device=h.device, dtype=torch.long)
        e = self.step_emb(idx).to(h.dtype)
        if h.dim() == 4:
            return h + e.view(1, 1, 1, -1)
        return h + e.view(1, 1, -1)

    def _run_step(
        self,
        h: torch.Tensor,
        mask=None,
        step_caches: list | None = None,
        use_cache: bool = False,
        position_offset: int = 0,
        rotary_emb=None,
        alibi_bias=None,
    ):
        new_step_caches = [] if use_cache else None
        for idx, layer in enumerate(self.core_layers):
            layer_cache = step_caches[idx] if (step_caches is not None and idx < len(step_caches)) else None
            if use_cache:
                h, nc = layer(
                    h, mask=mask, past_key_value=layer_cache, use_cache=True,
                    position_offset=position_offset, rotary_emb=rotary_emb, alibi_bias=alibi_bias,
                )
                new_step_caches.append(nc)
            else:
                if getattr(self.cfg, "gradient_checkpointing", False) and self.training:
                    def _fn(inp, _layer=layer):
                        return _layer(
                            inp, mask=mask, position_offset=position_offset,
                            rotary_emb=rotary_emb, alibi_bias=alibi_bias,
                        )
                    h = torch.utils.checkpoint.checkpoint(_fn, h, use_reentrant=False)
                else:
                    h = layer(
                        h, mask=mask, position_offset=position_offset,
                        rotary_emb=rotary_emb, alibi_bias=alibi_bias,
                    )
        return h, new_step_caches

    def forward(
        self,
        x0: torch.Tensor,
        mask=None,
        past_key_values: list | None = None,
        use_cache: bool = False,
        position_offset: int = 0,
        rotary_emb=None,
        alibi_bias=None,
        num_loops: int | None = None,
    ):
        n_loops = num_loops if num_loops is not None else self.num_loops
        h = x0
        all_new_caches = [] if use_cache else None

        if self.halting_type == "fixed":
            for step in range(n_loops):
                if self.training and self.bptt_steps is not None and step < (n_loops - self.bptt_steps):
                    h = h.detach()
                h = self._inject(h, x0)
                h = self._apply_step_emb(h, step)
                step_caches = past_key_values[step] if (past_key_values is not None and step < len(past_key_values)) else None
                h, new_sc = self._run_step(
                    h, mask=mask, step_caches=step_caches, use_cache=use_cache,
                    position_offset=position_offset, rotary_emb=rotary_emb, alibi_bias=alibi_bias,
                )
                if use_cache:
                    all_new_caches.append(new_sc)
            self._ponder_loss = torch.zeros((), device=x0.device, dtype=x0.dtype)
            self._last_avg_steps = float(n_loops)
            return (h, all_new_caches) if use_cache else h

        if self.halting_type == "act":
            # Adaptive Computation Time (Graves 2016 / Universal Transformer)
            shape = x0.shape[:2]  # (B, T)
            cum_prob = torch.zeros(shape, device=x0.device, dtype=torch.float32)
            remainders = torch.zeros(shape, device=x0.device, dtype=torch.float32)
            n_updates = torch.zeros(shape, device=x0.device, dtype=torch.float32)
            still_running = torch.ones(shape, device=x0.device, dtype=torch.bool)
            out = torch.zeros_like(x0)

            for step in range(n_loops):
                if self.training and self.bptt_steps is not None and step < (n_loops - self.bptt_steps):
                    h = h.detach()
                h = self._inject(h, x0)
                h = self._apply_step_emb(h, step)
                step_caches = past_key_values[step] if (past_key_values is not None and step < len(past_key_values)) else None
                h, new_sc = self._run_step(
                    h, mask=mask, step_caches=step_caches, use_cache=use_cache,
                    position_offset=position_offset, rotary_emb=rotary_emb, alibi_bias=alibi_bias,
                )
                if use_cache:
                    all_new_caches.append(new_sc)

                h_for_halt = h.mean(dim=-2) if h.dim() == 4 else h
                p = torch.sigmoid(self.halting_proj(h_for_halt).squeeze(-1)).float()  # (B, T)

                new_halted = (cum_prob + p > self.act_threshold) & still_running
                if step == n_loops - 1:
                    new_halted = still_running

                update_weights = torch.where(new_halted, 1.0 - cum_prob, p)
                update_weights = torch.where(still_running, update_weights, torch.zeros_like(update_weights))

                remainders = torch.where(new_halted, 1.0 - cum_prob, remainders)
                cum_prob = cum_prob + torch.where(still_running, p, torch.zeros_like(p))
                n_updates = n_updates + still_running.float()
                still_running = still_running & (~new_halted)

                w_view = update_weights.to(h.dtype).unsqueeze(-1)
                if h.dim() == 4:
                    w_view = w_view.unsqueeze(-1)
                out = out + w_view * h

                if not use_cache and not self.training and not still_running.any():
                    break

            ponder_cost = (n_updates + remainders).mean()
            self._ponder_loss = self.ponder_cost_coef * ponder_cost.to(x0.dtype)
            self._last_avg_steps = float(n_updates.mean().item())
            return (out, all_new_caches) if use_cache else out

        # PonderNet (Banino et al., 2021)
        shape = x0.shape[:2]
        unhalted_prob = torch.ones(shape, device=x0.device, dtype=torch.float32)
        out = torch.zeros_like(x0)
        step_probs = []

        for step in range(n_loops):
            if self.training and self.bptt_steps is not None and step < (n_loops - self.bptt_steps):
                h = h.detach()
            h = self._inject(h, x0)
            h = self._apply_step_emb(h, step)
            step_caches = past_key_values[step] if (past_key_values is not None and step < len(past_key_values)) else None
            h, new_sc = self._run_step(
                h, mask=mask, step_caches=step_caches, use_cache=use_cache,
                position_offset=position_offset, rotary_emb=rotary_emb, alibi_bias=alibi_bias,
            )
            if use_cache:
                all_new_caches.append(new_sc)

            h_for_halt = h.mean(dim=-2) if h.dim() == 4 else h
            lam = torch.sigmoid(self.halting_proj(h_for_halt).squeeze(-1)).float()
            if step == n_loops - 1:
                p_n = unhalted_prob
            else:
                p_n = unhalted_prob * lam
                unhalted_prob = unhalted_prob * (1.0 - lam)
            step_probs.append(p_n)

            w_view = p_n.to(h.dtype).unsqueeze(-1)
            if h.dim() == 4:
                w_view = w_view.unsqueeze(-1)
            out = out + w_view * h

        probs_t = torch.stack(step_probs, dim=-1).clamp_min(1e-8)  # (B, T, n_loops)
        # Geometric prior p_G(n) = (1 - prior)^n * prior, normalized over n_loops
        steps_idx = torch.arange(n_loops, device=x0.device, dtype=torch.float32)
        prior = ((1.0 - self.ponder_prior) ** steps_idx) * self.ponder_prior
        prior = prior / prior.sum()
        kl_div = (probs_t * (probs_t.log() - prior.view(1, 1, -1).log())).sum(dim=-1).mean()
        self._ponder_loss = self.ponder_cost_coef * kl_div.to(x0.dtype)
        self._last_avg_steps = float((probs_t * (steps_idx + 1).view(1, 1, -1)).sum(dim=-1).mean().item())
        return (out, all_new_caches) if use_cache else out

    def auxiliary_losses(self) -> list[torch.Tensor]:
        losses = []
        if self._ponder_loss is not None and self.halting_type in ("act", "ponder"):
            losses.append(self._ponder_loss)
        for layer in self.core_layers:
            losses.extend(layer.auxiliary_losses())
        return losses

    def update_moe_biases(self):
        for layer in self.core_layers:
            layer.update_moe_biases()

    def get_moe_stats(self) -> list[dict[str, float]]:
        stats = []
        for layer in self.core_layers:
            s = layer.get_moe_stats()
            if s:
                stats.append(s)
        return stats

    def get_looped_stats(self) -> dict[str, float]:
        ponder_val = float(self._ponder_loss.detach().item()) if torch.is_tensor(self._ponder_loss) else float(self._ponder_loss)
        return {
            "AvgSteps": float(self._last_avg_steps),
            "PonderLoss": ponder_val,
        }
