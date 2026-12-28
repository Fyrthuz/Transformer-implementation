import torch
import torch.nn.functional as F
from .kv_cache import ModelCache


def _logits_to_probs(logits: torch.Tensor, temperature: float = 0.0, top_p: float = 1.0) -> torch.Tensor:
    if temperature <= 0.0:
        probs = torch.zeros_like(logits, dtype=torch.float32)
        probs.scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1.0)
        return probs
    scaled = logits.float() / temperature
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_remove = cum_probs > top_p
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False
        remove_mask = sorted_remove.scatter(-1, sorted_indices, sorted_remove)
        scaled = scaled.masked_fill(remove_mask, float("-inf"))
    return F.softmax(scaled, dim=-1)


@torch.no_grad()
def speculative_generate(
    target_model,
    input_ids: torch.Tensor,
    draft_model=None,
    max_new_tokens: int = 64,
    gamma: int = 4,
    temperature: float = 0.0,
    top_p: float = 1.0,
    eos_token_id: int | None = None,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Speculative decoding supporting either an external draft model or native MTP heads.

    Uses exact Leviathan et al. rejection sampling (or exact greedy match when
    temperature == 0) with KV-cache cropping on rejection. Currently supports
    batch_size == 1 cleanly for maximum correctness and clarity.

    Returns:
        (generated_ids, stats_dict)
    """
    assert input_ids.size(0) == 1, "speculative_generate currently expects batch_size == 1"
    target_model.eval()
    if draft_model is not None:
        draft_model.eval()

    use_mtp = draft_model is None and getattr(target_model, "mtp_head", None) is not None
    if draft_model is None and not use_mtp:
        raise ValueError("Provide either draft_model or a target_model with mtp_num_heads > 0")

    generated = input_ids.clone().to(device)
    target_cache = None
    draft_cache = None

    total_drafted = 0
    total_accepted = 0
    verify_steps = 0

    # Initial prefill on target
    mask = target_model.generate_causal_mask(generated.size(1), device)
    target_hidden, target_cache = target_model.forward_hidden(generated, mask=mask, use_cache=True)
    last_target_logits = target_model.output_layer(target_hidden[:, -1:, :])

    last_draft_logits = None
    if draft_model is not None:
        d_mask = draft_model.generate_causal_mask(generated.size(1), device)
        d_out, draft_cache = draft_model(generated, mask=d_mask, use_cache=True)
        last_draft_logits = d_out[:, -1:, :]

    tokens_generated = 0
    while tokens_generated < max_new_tokens:
        cur_gamma = min(gamma, max_new_tokens - tokens_generated)
        if use_mtp:
            cur_gamma = min(cur_gamma, target_model.mtp_head.num_heads)

        # Sample the anchor token from target or draft
        if use_mtp:
            first_probs = _logits_to_probs(last_target_logits[:, -1, :], temperature=temperature, top_p=top_p)
            first_tok = first_probs.argmax(dim=-1, keepdim=True) if temperature <= 0.0 else torch.multinomial(first_probs, 1)
            generated = torch.cat([generated, first_tok], dim=1)
            tokens_generated += 1
            if eos_token_id is not None and (first_tok == eos_token_id).all():
                break
            if tokens_generated >= max_new_tokens:
                break
            cur_gamma = min(cur_gamma, max_new_tokens - tokens_generated)
            draft_ids, draft_probs_list = target_model.mtp_head.predict_draft_tokens(
                target_hidden[:, -1:, :],
                first_tok,
                target_model.embedding.token_embedding,
                target_model.output_layer,
                temperature=temperature,
            )
            draft_ids = draft_ids[:, :cur_gamma]
            draft_probs_list = draft_probs_list[:cur_gamma]
            verify_input = torch.cat([first_tok, draft_ids], dim=1)  # (1, 1 + cur_gamma)
            prefix_len = target_cache.seq_len
        else:
            draft_tokens = []
            draft_probs_list = []
            cur_d_logits = last_draft_logits
            # Draft step-by-step using draft KV-cache starting from last_draft_logits
            for step_i in range(cur_gamma):
                d_probs = _logits_to_probs(cur_d_logits[:, -1, :], temperature=temperature, top_p=top_p)
                tok = d_probs.argmax(dim=-1, keepdim=True) if temperature <= 0.0 else torch.multinomial(d_probs, 1)
                draft_tokens.append(tok)
                draft_probs_list.append(d_probs)
                if step_i < cur_gamma - 1:
                    d_out, draft_cache = draft_model(tok, mask=None, past_key_values=draft_cache, use_cache=True)
                    cur_d_logits = d_out[:, -1:, :]
            draft_ids = torch.cat(draft_tokens, dim=1)  # (1, cur_gamma)
            verify_input = draft_ids
            prefix_len = target_cache.seq_len

        total_drafted += cur_gamma
        verify_steps += 1

        # Verify all drafted tokens in ONE target forward pass
        if use_mtp:
            t_len = verify_input.size(1)
            v_mask = torch.ones(1, t_len, prefix_len + t_len, device=device)
            # Causal within the new suffix block
            suffix_tril = torch.tril(torch.ones(t_len, t_len, device=device))
            v_mask[0, :, prefix_len:] = suffix_tril
            target_hidden, target_cache = target_model.forward_hidden(
                verify_input, mask=v_mask, past_key_values=target_cache, use_cache=True,
            )
            t_logits = target_model.output_layer(target_hidden)  # (1, 1 + cur_gamma, V)
            candidate_logits = t_logits[:, :cur_gamma, :]
        else:
            # We already have target logits for the first draft token from last_target_logits
            t_len = verify_input.size(1)
            v_mask = torch.ones(1, t_len, prefix_len + t_len, device=device)
            suffix_tril = torch.tril(torch.ones(t_len, t_len, device=device))
            v_mask[0, :, prefix_len:] = suffix_tril
            target_hidden, target_cache = target_model.forward_hidden(
                verify_input, mask=v_mask, past_key_values=target_cache, use_cache=True,
            )
            t_logits = target_model.output_layer(target_hidden)  # (1, cur_gamma, V)
            candidate_logits = torch.cat([last_target_logits, t_logits[:, :-1, :]], dim=1)

        accepted_count = 0
        bonus_tok = None
        for i in range(cur_gamma):
            d_tok = draft_ids[:, i]  # (1,)
            p_vec = _logits_to_probs(candidate_logits[:, i, :], temperature=temperature, top_p=top_p)
            q_vec = draft_probs_list[i]

            if temperature <= 0.0:
                t_tok = p_vec.argmax(dim=-1)
                if (t_tok == d_tok).all():
                    accepted_count += 1
                    if eos_token_id is not None and (d_tok == eos_token_id).all():
                        break
                else:
                    bonus_tok = t_tok.unsqueeze(1)
                    break
            else:
                p_x = p_vec.gather(-1, d_tok.unsqueeze(1)).squeeze(1)
                q_x = q_vec.gather(-1, d_tok.unsqueeze(1)).squeeze(1).clamp_min(1e-12)
                accept_prob = torch.clamp(p_x / q_x, max=1.0)
                if torch.rand(1, device=device).item() <= accept_prob.item():
                    accepted_count += 1
                    if eos_token_id is not None and (d_tok == eos_token_id).all():
                        break
                else:
                    residual = torch.clamp(p_vec - q_vec, min=0.0)
                    r_sum = residual.sum(dim=-1, keepdim=True)
                    if r_sum.item() > 1e-8:
                        bonus_tok = torch.multinomial(residual / r_sum, num_samples=1)
                    else:
                        bonus_tok = torch.multinomial(p_vec, num_samples=1)
                    break

        total_accepted += accepted_count
        if accepted_count > 0:
            accepted_slice = draft_ids[:, :accepted_count]
            generated = torch.cat([generated, accepted_slice], dim=1)
            tokens_generated += accepted_count

        # Crop target KV-cache to keep only accepted prefix
        if use_mtp:
            keep_len = prefix_len + 1 + accepted_count
        else:
            keep_len = prefix_len + accepted_count
        target_cache.crop(keep_len)

        if accepted_count == cur_gamma and tokens_generated < max_new_tokens:
            # All drafted tokens accepted! Sample bonus token from target's last position
            last_target_logits = t_logits[:, cur_gamma - (0 if use_mtp else 1):cur_gamma + (1 if use_mtp else 0), :]
            if not use_mtp:
                last_target_logits = t_logits[:, -1:, :]
            else:
                last_target_logits = t_logits[:, -1:, :]
            if not use_mtp:
                bonus_probs = _logits_to_probs(last_target_logits[:, -1, :], temperature=temperature, top_p=top_p)
                bonus_tok = bonus_probs.argmax(dim=-1, keepdim=True) if temperature <= 0.0 else torch.multinomial(bonus_probs, 1)
                generated = torch.cat([generated, bonus_tok], dim=1)
                tokens_generated += 1
                # Sync target_cache with the bonus token on next step by feeding it
                if eos_token_id is not None and (bonus_tok == eos_token_id).all():
                    break
                b_hidden, target_cache = target_model.forward_hidden(bonus_tok, mask=None, past_key_values=target_cache, use_cache=True)
                last_target_logits = target_model.output_layer(b_hidden)
                # Sync draft cache with accepted + bonus
                if draft_cache is not None:
                    draft_cache.crop(generated.size(1) - 1)
                    d_out, draft_cache = draft_model(bonus_tok, mask=None, past_key_values=draft_cache, use_cache=True)
                    last_draft_logits = d_out[:, -1:, :]
            else:
                target_hidden = target_hidden[:, -1:, :]
        elif bonus_tok is not None and tokens_generated < max_new_tokens:
            generated = torch.cat([generated, bonus_tok], dim=1)
            tokens_generated += 1
            if eos_token_id is not None and (bonus_tok == eos_token_id).all():
                break
            b_hidden, target_cache = target_model.forward_hidden(bonus_tok, mask=None, past_key_values=target_cache, use_cache=True)
            last_target_logits = target_model.output_layer(b_hidden)
            target_hidden = b_hidden
            if draft_cache is not None:
                draft_cache.crop(generated.size(1) - 1)
                d_out, draft_cache = draft_model(bonus_tok, mask=None, past_key_values=draft_cache, use_cache=True)
                last_draft_logits = d_out[:, -1:, :]
        else:
            break

        if eos_token_id is not None and (generated[:, -1] == eos_token_id).all():
            break

    stats = {
        "drafted_tokens": float(total_drafted),
        "accepted_tokens": float(total_accepted),
        "verify_steps": float(verify_steps),
        "acceptance_rate": float(total_accepted / max(total_drafted, 1)),
        "tokens_per_step": float(tokens_generated / max(verify_steps, 1)),
    }
    return generated, stats
