"""Multi-turn ReAct AgentLoop executing `<tool_call>` blocks inside a defensive ToolRegistry."""
from dataclasses import dataclass, field
from typing import Any
import torch

from .protocol import (
    TOOL_CALL_CLOSE,
    format_tool_response,
    parse_tool_calls,
    strip_tool_blocks,
)
from .tools import ToolRegistry, build_default_cyber_registry


@dataclass
class AgentTrace:
    prompt: str
    full_text: str
    final_answer: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    num_turns: int = 1
    total_tokens: int = 0


class AgentLoop:
    """Iteratively generates model turns, executes `<tool_call>` blocks, and feeds back `<tool_response>`."""

    def __init__(
        self,
        model,
        tokenizer,
        registry: ToolRegistry | None = None,
        device: str | torch.device = "cpu",
        max_turns: int = 4,
        max_new_tokens_per_turn: int = 160,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.registry = registry or build_default_cyber_registry()
        self.device = torch.device(device)
        self.max_turns = max(1, int(max_turns))
        self.max_new_tokens_per_turn = max(8, int(max_new_tokens_per_turn))

    @torch.no_grad()
    def run(
        self,
        prompt: str,
        temperature: float = 0.0,
        top_p: float | None = None,
        num_loops: int | None = None,
    ) -> AgentTrace:
        self.model.eval()
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        max_ctx = min(2048, self.model.cfg.model.position.max_len)

        context_text = prompt
        generated_parts: list[str] = []
        all_calls: list[dict[str, Any]] = []
        all_results: list[dict[str, Any]] = []
        total_toks = 0
        turns = 0

        for turn in range(self.max_turns):
            turns = turn + 1
            p_ids = self.tokenizer.encode(context_text) or [0]
            if len(p_ids) >= max_ctx:
                p_ids = p_ids[-(max_ctx - 8):]
            inp = torch.tensor([p_ids], dtype=torch.long, device=self.device)
            budget = min(self.max_new_tokens_per_turn, max(8, max_ctx - inp.size(1)))
            out = self.model.generate(
                inp,
                max_new_tokens=budget,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=eos_id,
                device=self.device,
                use_cache=True,
                num_loops=num_loops,
            )
            new_ids = out[0, inp.size(1):].tolist()
            total_toks += len(new_ids)
            turn_text = self.tokenizer.decode(new_ids)
            if eos_id is not None:
                turn_text = turn_text.replace("<eos>", "")

            # Trim anything generated right after the first </tool_call> so tool runs cleanly
            if TOOL_CALL_CLOSE in turn_text and turn < self.max_turns - 1:
                end_idx = turn_text.index(TOOL_CALL_CLOSE) + len(TOOL_CALL_CLOSE)
                trimmed = turn_text[:end_idx]
                calls = parse_tool_calls(trimmed)
                if calls:
                    generated_parts.append(trimmed)
                    tc = calls[-1]
                    all_calls.append(tc)
                    result = self.registry.execute(tc["name"], tc["arguments"])
                    all_results.append(result)
                    resp_block = "\n" + format_tool_response(tc["name"], result) + "\n"
                    generated_parts.append(resp_block)
                    context_text = prompt + "".join(generated_parts)
                    continue

            generated_parts.append(turn_text)
            break

        full_text = "".join(generated_parts).strip()
        final_answer = strip_tool_blocks(full_text)
        return AgentTrace(
            prompt=prompt,
            full_text=full_text,
            final_answer=final_answer,
            tool_calls=all_calls,
            tool_results=all_results,
            num_turns=turns,
            total_tokens=total_toks,
        )
