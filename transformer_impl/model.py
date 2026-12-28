import torch
import torch.nn as nn
import torch.nn.functional as F
from transformer_impl.config import ExperimentConfig, resolve_layer_model_config
from transformer_impl.embedding import TransformerEmbedding
from transformer_impl.norm import get_norm
from transformer_impl.blocks import (
    TransformerBlock,
    LoopedCore,
    HyperConnectionStreamAdapter,
    MultiTokenPredictionHead,
)
from transformer_impl.position.rope import RotaryEmbeddingCache
from transformer_impl.position.yarn import YaRNRotaryCache
from transformer_impl.position.alibi import build_alibi_bias
from transformer_impl.inference.kv_cache import ModelCache


class Transformer(nn.Module):
    def __init__(self, config: ExperimentConfig, vocab_size: int):
        super().__init__()
        self.cfg = config
        self.vocab_size = vocab_size
        model_cfg = config.model
        self.architecture = getattr(model_cfg, "architecture", "standard")
        self.residual_type = getattr(model_cfg, "residual_type", "standard")
        self.gradient_checkpointing = getattr(model_cfg, "gradient_checkpointing", False)
        self.pos_type = model_cfg.position.type
        self.apply_pos_to_qk = getattr(model_cfg.position, "apply_to_qk", True)

        self.embedding = TransformerEmbedding(vocab_size, model_cfg)

        # Build shared Q/K rotary cache when applicable (RoPE or YaRN)
        self.rotary_emb = None
        if self.pos_type in ("rope", "yarn") and self.apply_pos_to_qk:
            head_dim = model_cfg.d_model // max(1, model_cfg.attention.num_heads)
            if self.pos_type == "yarn":
                self.rotary_emb = YaRNRotaryCache(
                    dim=head_dim,
                    max_len=model_cfg.position.max_len,
                    theta=model_cfg.position.rope_theta,
                    yarn_scale=getattr(model_cfg.position, "yarn_scale", 2.0),
                    original_max_len=getattr(model_cfg.position, "original_max_len", 512),
                )
            else:
                self.rotary_emb = RotaryEmbeddingCache(
                    dim=head_dim,
                    max_len=model_cfg.position.max_len,
                    theta=model_cfg.position.rope_theta,
                )

        # Hyper-connection stream adapter (only used when residual_type == 'mhc')
        if self.residual_type == "mhc":
            self.hc_adapter = HyperConnectionStreamAdapter(
                model_cfg.d_model,
                expansion_rate=getattr(model_cfg, "hc_expansion_rate", 4),
            )
        else:
            self.hc_adapter = None

        if self.architecture == "looped":
            loop_cfg = model_cfg.looped
            total_l = loop_cfg.prelude_layers + loop_cfg.core_layers + loop_cfg.coda_layers
            self.prelude_layers = nn.ModuleList([
                TransformerBlock(resolve_layer_model_config(model_cfg, i), layer_idx=i, num_layers=total_l)
                for i in range(loop_cfg.prelude_layers)
            ])
            self.looped_core = LoopedCore(model_cfg, start_layer_idx=loop_cfg.prelude_layers, total_layers=total_l)
            self.coda_layers = nn.ModuleList([
                TransformerBlock(
                    resolve_layer_model_config(model_cfg, loop_cfg.prelude_layers + loop_cfg.core_layers + i),
                    layer_idx=loop_cfg.prelude_layers + loop_cfg.core_layers + i,
                    num_layers=total_l,
                )
                for i in range(loop_cfg.coda_layers)
            ])
            # Alias for helpers inspecting model.layers
            self.layers = nn.ModuleList(list(self.prelude_layers) + list(self.looped_core.core_layers) + list(self.coda_layers))
        else:
            self.prelude_layers = None
            self.looped_core = None
            self.coda_layers = None
            self.layers = nn.ModuleList([
                TransformerBlock(
                    resolve_layer_model_config(model_cfg, i),
                    layer_idx=i,
                    num_layers=model_cfg.num_layers,
                )
                for i in range(model_cfg.num_layers)
            ])

        norm_type = getattr(model_cfg, "norm_type", "layernorm")
        self.ln_f = get_norm(norm_type, model_cfg.d_model)
        self.output_layer = nn.Linear(model_cfg.d_model, vocab_size, bias=not getattr(model_cfg, "tie_word_embeddings", False))
        if getattr(model_cfg, "tie_word_embeddings", False):
            self.output_layer.weight = self.embedding.token_embedding.weight

        if getattr(model_cfg, "mtp_num_heads", 0) > 0:
            self.mtp_head = MultiTokenPredictionHead(model_cfg)
        else:
            self.mtp_head = None

        self.v_head = None
        self._last_mtp_loss: torch.Tensor | None = None

    def _get_alibi_bias(self, seq_len_q: int, seq_len_k: int, device: torch.device, dtype: torch.dtype, position_offset: int = 0):
        if self.pos_type != "alibi":
            return None
        return build_alibi_bias(
            seq_len_q=seq_len_q,
            seq_len_k=seq_len_k,
            num_heads=self.cfg.model.attention.num_heads,
            device=device,
            dtype=dtype,
            position_offset=position_offset,
        )

    def _run_layer(self, layer, h, mask, layer_cache, use_cache, position_offset, alibi_bias):
        if self.gradient_checkpointing and self.training and not use_cache:
            def _fn(inp):
                return layer(
                    inp, mask=mask, position_offset=position_offset,
                    rotary_emb=self.rotary_emb, alibi_bias=alibi_bias,
                )
            return torch.utils.checkpoint.checkpoint(_fn, h, use_reentrant=False), None
        if use_cache:
            return layer(
                h, mask=mask, past_key_value=layer_cache, use_cache=True,
                position_offset=position_offset, rotary_emb=self.rotary_emb, alibi_bias=alibi_bias,
            )
        return layer(
            h, mask=mask, position_offset=position_offset,
            rotary_emb=self.rotary_emb, alibi_bias=alibi_bias,
        ), None

    def _forward_backbone(
        self,
        x: torch.Tensor,
        mask=None,
        past_key_values: ModelCache | None = None,
        use_cache: bool = False,
        num_loops: int | None = None,
    ):
        position_offset = past_key_values.seq_len if past_key_values is not None else 0
        T_q = x.size(1)
        T_k = position_offset + T_q

        h = self.embedding(x, position_offset=position_offset)
        alibi_bias = self._get_alibi_bias(T_q, T_k, h.device, h.dtype, position_offset=position_offset)

        if self.hc_adapter is not None:
            h = self.hc_adapter.expand(h)

        if self.architecture == "looped":
            new_cache = past_key_values if past_key_values is not None else (
                ModelCache(len(self.prelude_layers) + 1 + len(self.coda_layers)) if use_cache else None
            )
            idx = 0
            for layer in self.prelude_layers:
                lc = new_cache[idx] if (new_cache is not None) else None
                h, nc = self._run_layer(layer, h, mask, lc, use_cache, position_offset, alibi_bias)
                if use_cache:
                    new_cache[idx] = nc
                idx += 1

            core_cache = new_cache[idx] if new_cache is not None else None
            if use_cache:
                h, nc_core = self.looped_core(
                    h, mask=mask, past_key_values=core_cache, use_cache=True,
                    position_offset=position_offset, rotary_emb=self.rotary_emb,
                    alibi_bias=alibi_bias, num_loops=num_loops,
                )
                new_cache[idx] = nc_core
            else:
                h = self.looped_core(
                    h, mask=mask, position_offset=position_offset,
                    rotary_emb=self.rotary_emb, alibi_bias=alibi_bias, num_loops=num_loops,
                )
            idx += 1

            for layer in self.coda_layers:
                lc = new_cache[idx] if new_cache is not None else None
                h, nc = self._run_layer(layer, h, mask, lc, use_cache, position_offset, alibi_bias)
                if use_cache:
                    new_cache[idx] = nc
                idx += 1
        else:
            new_cache = past_key_values if past_key_values is not None else (
                ModelCache(len(self.layers)) if use_cache else None
            )
            for i, layer in enumerate(self.layers):
                lc = new_cache[i] if new_cache is not None else None
                h, nc = self._run_layer(layer, h, mask, lc, use_cache, position_offset, alibi_bias)
                if use_cache:
                    new_cache[i] = nc

        if self.hc_adapter is not None:
            h = self.hc_adapter.collapse(h)
        h = self.ln_f(h)
        return h, new_cache

    def forward(
        self,
        x: torch.Tensor,
        mask=None,
        past_key_values: ModelCache | None = None,
        use_cache: bool = False,
        num_loops: int | None = None,
    ):
        hidden, new_cache = self._forward_backbone(
            x, mask=mask, past_key_values=past_key_values, use_cache=use_cache, num_loops=num_loops,
        )
        logits = self.output_layer(hidden)
        if use_cache:
            return logits, new_cache
        return logits

    def forward_hidden(
        self,
        x: torch.Tensor,
        mask=None,
        past_key_values: ModelCache | None = None,
        use_cache: bool = False,
        num_loops: int | None = None,
    ):
        hidden, new_cache = self._forward_backbone(
            x, mask=mask, past_key_values=past_key_values, use_cache=use_cache, num_loops=num_loops,
        )
        if use_cache:
            return hidden, new_cache
        return hidden

    def forward_with_mtp(
        self,
        tokens: torch.Tensor,
        mask=None,
        loss_fn=None,
        num_loops: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run forward on tokens[:, :-1] and compute MTP auxiliary loss predicting tokens[:, 2:]."""
        inputs = tokens[:, :-1]
        hidden = self.forward_hidden(inputs, mask=mask, num_loops=num_loops)
        logits = self.output_layer(hidden)
        if self.mtp_head is not None:
            mtp_loss = self.mtp_head.compute_mtp_loss(
                hidden, tokens, self.embedding.token_embedding, self.output_layer,
                loss_fn=loss_fn, mask_fn=self.generate_causal_mask,
            )
            self._last_mtp_loss = mtp_loss
        else:
            mtp_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)
            self._last_mtp_loss = None
        return logits, mtp_loss

    def forward_value(self, x: torch.Tensor, mask=None):
        hidden = self.forward_hidden(x, mask=mask)
        if self.v_head is None:
            self.add_value_head()
        return self.v_head(hidden).squeeze(-1)

    def add_value_head(self):
        if self.v_head is None:
            self.v_head = nn.Linear(self.cfg.model.d_model, 1)
            if hasattr(self, "output_layer") and self.output_layer.weight.device:
                self.v_head = self.v_head.to(self.output_layer.weight.device)

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        temperature: float = 0.7,
        top_k: int | None = None,
        top_p: float | None = None,
        generated: torch.Tensor | None = None,
        repetition_penalty: float = 1.0,
    ) -> torch.Tensor:
        if repetition_penalty != 1.0 and generated is not None:
            for b in range(logits.size(0)):
                seen = generated[b].unique()
                vals = logits[b, seen]
                logits[b, seen] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)

        if temperature <= 0.0:
            return logits.argmax(dim=-1, keepdim=True)

        logits = logits / temperature
        if top_k is not None and top_k > 0:
            k = min(top_k, logits.size(-1))
            thresh = torch.topk(logits, k, dim=-1).values[:, -1:]
            logits = logits.masked_fill(logits < thresh, float("-inf"))
        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_remove = cum_probs > top_p
            sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
            sorted_remove[:, 0] = False
            remove_mask = sorted_remove.scatter(1, sorted_indices, sorted_remove)
            logits = logits.masked_fill(remove_mask, float("-inf"))

        probs = F.softmax(logits.float(), dim=-1)
        return torch.multinomial(probs, num_samples=1)

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        eos_token_id: int | None = None,
        device: str | torch.device = "cpu",
        use_cache: bool = True,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        num_loops: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        generated = input_ids.clone().to(device)
        max_ctx = min(2048, self.cfg.model.position.max_len)

        with torch.no_grad():
            if use_cache:
                cond = generated[:, -max_ctx:] if generated.size(1) > max_ctx else generated
                mask = self.generate_causal_mask(cond.size(1), device)
                logits, cache = self(cond, mask=mask, use_cache=True, num_loops=num_loops)

                for _ in range(max_new_tokens):
                    next_ids = self._sample_next_token(
                        logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p,
                        generated=generated, repetition_penalty=repetition_penalty,
                    )
                    generated = torch.cat([generated, next_ids], dim=1)
                    if eos_token_id is not None and (next_ids == eos_token_id).all():
                        break
                    # Guard against exceeding positional cache max_len
                    if cache.seq_len >= max_ctx:
                        cond = generated[:, -max_ctx:]
                        mask = self.generate_causal_mask(cond.size(1), device)
                        logits, cache = self(cond, mask=mask, use_cache=True, num_loops=num_loops)
                    else:
                        logits, cache = self(next_ids, mask=None, past_key_values=cache, use_cache=True, num_loops=num_loops)
            else:
                for _ in range(max_new_tokens):
                    input_cond = generated[:, -max_ctx:] if generated.size(1) > max_ctx else generated
                    mask = self.generate_causal_mask(input_cond.size(1), device)
                    logits = self(input_cond, mask=mask, use_cache=False, num_loops=num_loops)
                    next_ids = self._sample_next_token(
                        logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p,
                        generated=generated, repetition_penalty=repetition_penalty,
                    )
                    generated = torch.cat([generated, next_ids], dim=1)
                    if eos_token_id is not None and (next_ids == eos_token_id).all():
                        break
        return generated

    def auxiliary_losses(self):
        losses = []
        if self.architecture == "looped":
            for layer in self.prelude_layers:
                losses.extend(layer.auxiliary_losses())
            losses.extend(self.looped_core.auxiliary_losses())
            for layer in self.coda_layers:
                losses.extend(layer.auxiliary_losses())
        else:
            for layer in self.layers:
                losses.extend(layer.auxiliary_losses())
        return losses

    def update_moe_biases(self):
        for layer in self.layers:
            if hasattr(layer, "update_moe_biases"):
                layer.update_moe_biases()

    def get_moe_stats(self) -> dict[str, float]:
        stats_list = []
        for layer in self.layers:
            if hasattr(layer, "get_moe_stats"):
                s = layer.get_moe_stats()
                if s:
                    stats_list.append(s)
        if not stats_list:
            return {}
        keys = stats_list[0].keys()
        return {k: sum(s.get(k, 0.0) for s in stats_list) / len(stats_list) for k in keys}

    def get_looped_stats(self) -> dict[str, float]:
        if self.looped_core is not None and hasattr(self.looped_core, "get_looped_stats"):
            return self.looped_core.get_looped_stats()
        return {}

    def generate_causal_mask(self, seq_len: int, device):
        m = torch.tril(torch.ones(seq_len, seq_len, device=device)).unsqueeze(0)
        m._is_causal_tril = True
        return m
