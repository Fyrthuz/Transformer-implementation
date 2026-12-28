from collections import Counter
from dataclasses import dataclass, field
from typing import Any
import torch
from transformer_impl.verifiers.math_verifier import extract_math_answer


def parse_reasoning_output(text: str) -> tuple[str, str]:
    """Split model completion into (thinking_trace, final_answer_text)."""
    start_tag = "<think>"
    end_tag = "</think>"
    if "<thinking>" in text and "</thinking>" in text:
        start_tag, end_tag = "<thinking>", "</thinking>"

    if start_tag in text and end_tag in text:
        s = text.index(start_tag) + len(start_tag)
        e = text.rindex(end_tag)
        if e >= s:
            thinking = text[s:e].strip()
            answer = text[e + len(end_tag):].strip()
            return thinking, answer
    elif end_tag in text:
        e = text.rindex(end_tag)
        return text[:e].strip(), text[e + len(end_tag):].strip()
    return "", text.strip()


@dataclass
class ReasoningResult:
    prompt: str
    thinking: str
    answer: str
    extracted_answer: str | None
    full_text: str
    think_tokens: int
    total_tokens: int
    num_loops: int | None = None
    votes: dict[str, int] = field(default_factory=dict)
    score: float = 0.0


class ReasoningGenerator:
    """Test-time compute generator for reasoning models.

    Supports:
    - Budget Forcing (s1-style): enforces min_think_tokens by replacing early </think>
      with a continuation prompt ("Wait, let me double check that step.\n"), and enforces
      max_think_tokens by injecting </think> so the model produces a final answer.
    - Latent Loop Scaling (LoopedTransformer): pass num_loops=K to increase recurrent depth.
    - Best-of-N / Self-Consistency: samples N traces and selects via majority vote over
      extracted answers, RewardModel score, or external verifier score.
    """

    def __init__(self, model, tokenizer, device: str | torch.device = "cpu"):
        self.model = model.eval().to(device)
        self.tokenizer = tokenizer
        self.device = torch.device(device)

    @torch.no_grad()
    def generate_with_budget_forcing(
        self,
        prompt: str,
        min_think_tokens: int = 0,
        max_think_tokens: int = 128,
        max_answer_tokens: int = 32,
        max_budget_extensions: int = 2,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        num_loops: int | None = None,
        continuation_text: str = "\nWait, let me check that step again.\n",
    ) -> ReasoningResult:
        self.model.eval()
        prompt_text = prompt if "<think>" in prompt else (prompt + "<think>\n")
        input_ids = self.tokenizer.encode(prompt_text) or [0]
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        think_end_id = getattr(self.tokenizer, "think_end_id", None)
        cont_ids = self.tokenizer.encode(continuation_text)

        max_ctx = min(2048, self.model.cfg.model.position.max_len)
        generated = torch.tensor([input_ids[-max_ctx:]], dtype=torch.long, device=self.device)
        prefix_len = generated.size(1)

        mask = self.model.generate_causal_mask(prefix_len, self.device)
        logits, cache = self.model(generated, mask=mask, use_cache=True, num_loops=num_loops)

        in_think = True
        think_tokens = 0
        answer_tokens = 0
        extensions_used = 0
        max_total = max_think_tokens + max_answer_tokens + max_budget_extensions * max(len(cont_ids), 1) + 4

        for _ in range(max_total):
            if not in_think and answer_tokens >= max_answer_tokens:
                break

            # Force closing </think> if max thinking budget is reached
            if in_think and think_tokens >= max_think_tokens:
                end_ids = [think_end_id] if think_end_id is not None else self.tokenizer.encode("\n</think>\n")
                end_t = torch.tensor([end_ids], dtype=torch.long, device=self.device)
                generated = torch.cat([generated, end_t], dim=1)
                in_think = False
                if cache.seq_len + end_t.size(1) <= max_ctx:
                    logits, cache = self.model(end_t, mask=None, past_key_values=cache, use_cache=True, num_loops=num_loops)
                else:
                    cond = generated[:, -max_ctx:]
                    logits, cache = self.model(cond, mask=self.model.generate_causal_mask(cond.size(1), self.device), use_cache=True, num_loops=num_loops)
                continue

            next_tok = self.model._sample_next_token(
                logits[:, -1, :].clone(),
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            tok_id = next_tok.item()

            # Min-think budget forcing (s1-style): delay early </think>
            is_end_think = (think_end_id is not None and tok_id == think_end_id)
            if in_think and is_end_think and think_tokens < min_think_tokens and extensions_used < max_budget_extensions and cont_ids:
                extensions_used += 1
                ext_t = torch.tensor([cont_ids], dtype=torch.long, device=self.device)
                generated = torch.cat([generated, ext_t], dim=1)
                think_tokens += ext_t.size(1)
                if cache.seq_len + ext_t.size(1) <= max_ctx:
                    logits, cache = self.model(ext_t, mask=None, past_key_values=cache, use_cache=True, num_loops=num_loops)
                else:
                    cond = generated[:, -max_ctx:]
                    logits, cache = self.model(cond, mask=self.model.generate_causal_mask(cond.size(1), self.device), use_cache=True, num_loops=num_loops)
                continue

            generated = torch.cat([generated, next_tok], dim=1)
            if in_think:
                if is_end_think:
                    in_think = False
                else:
                    think_tokens += 1
            else:
                answer_tokens += 1

            if eos_id is not None and tok_id == eos_id:
                break

            if cache.seq_len >= max_ctx:
                cond = generated[:, -max_ctx:]
                logits, cache = self.model(cond, mask=self.model.generate_causal_mask(cond.size(1), self.device), use_cache=True, num_loops=num_loops)
            else:
                logits, cache = self.model(next_tok, mask=None, past_key_values=cache, use_cache=True, num_loops=num_loops)

        gen_ids = generated[0, len(input_ids[-max_ctx:]):].tolist()
        raw_comp = self.tokenizer.decode(gen_ids)
        full_text = ("<think>\n" + raw_comp) if ("<think>" not in prompt and "<think>" not in raw_comp) else raw_comp
        thinking, answer = parse_reasoning_output(full_text)
        extracted = extract_math_answer(answer) or extract_math_answer(full_text)
        return ReasoningResult(
            prompt=prompt,
            thinking=thinking,
            answer=answer,
            extracted_answer=extracted,
            full_text=full_text,
            think_tokens=think_tokens,
            total_tokens=len(gen_ids),
            num_loops=num_loops,
        )

    @torch.no_grad()
    def generate_best_of_n(
        self,
        prompt: str,
        n: int = 4,
        strategy: str = "majority_vote",
        verifier=None,
        reward_model=None,
        reference: Any = None,
        temperature: float = 0.7,
        min_think_tokens: int = 0,
        max_think_tokens: int = 128,
        max_answer_tokens: int = 32,
        num_loops: int | None = None,
    ) -> ReasoningResult:
        candidates = [
            self.generate_with_budget_forcing(
                prompt=prompt,
                min_think_tokens=min_think_tokens,
                max_think_tokens=max_think_tokens,
                max_answer_tokens=max_answer_tokens,
                temperature=temperature,
                num_loops=num_loops,
            )
            for _ in range(max(1, n))
        ]

        if strategy == "verifier" and verifier is not None:
            for c in candidates:
                c.score = float(verifier.verify(c.full_text, reference=reference))
            best = max(candidates, key=lambda c: c.score)
            return best

        if strategy == "reward_model" and reward_model is not None:
            reward_model.eval()
            for c in candidates:
                ids = self.tokenizer.encode(prompt + c.full_text)
                inp = torch.tensor([ids or [0]], dtype=torch.long, device=self.device)
                c.score = float(reward_model(inp).item())
            best = max(candidates, key=lambda c: c.score)
            return best

        # Default: Self-Consistency majority vote over extracted answers
        valid_answers = [c.extracted_answer for c in candidates if c.extracted_answer is not None]
        counts = Counter(valid_answers)
        votes = dict(counts)
        if not counts:
            best = candidates[0]
            best.votes = votes
            return best
        winner, win_count = counts.most_common(1)[0]
        for c in candidates:
            if c.extracted_answer == winner:
                c.votes = votes
                c.score = win_count / len(candidates)
                return c
        candidates[0].votes = votes
        return candidates[0]
