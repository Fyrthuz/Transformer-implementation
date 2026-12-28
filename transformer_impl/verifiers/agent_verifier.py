"""Agent trajectory verifier scoring tool format, selection, and final verified answer."""
from typing import Any

from .base import BaseVerifier, register_verifier
from .cyber_verifier import CyberTaskVerifier
from transformer_impl.agents.protocol import (
    count_raw_tool_call_tags,
    parse_tool_calls,
    strip_tool_blocks,
)
from transformer_impl.agents.tools import build_default_cyber_registry


@register_verifier("cyber_agent")
class AgentTrajectoryVerifier(BaseVerifier):
    """Scores multi-turn defensive cybersecurity agent trajectories.

    Expected `reference` dict keys (all optional):
    - `require_tool`: bool (default True). If False, rewards answering directly without tool calls.
    - `expected_tools`: list[str] tool names expected to be invoked.
    - `task_type` / `expected` / `vector` / `score`: forwarded to `CyberTaskVerifier`.
    - `expected_keywords`: list[str] optional fallback answer check when no cyber task_type applies.
    """

    def __init__(self, config: dict | None = None):
        super().__init__(config=config)
        self._cyber = CyberTaskVerifier(config=config)
        self._valid_tools = set(build_default_cyber_registry().list_names())

    def verify(self, completion: str, reference: Any = None, **kwargs) -> float:
        if not completion:
            return 0.0
        ref = reference if isinstance(reference, dict) else {"expected": reference}
        require_tool = bool(ref.get("require_tool", True))
        expected_tools = [str(t) for t in (ref.get("expected_tools") or [])]

        raw_tag_count = count_raw_tool_call_tags(completion)
        parsed = parse_tool_calls(completion)
        called_names = [c["name"] for c in parsed]
        final_text = strip_tool_blocks(completion)

        # Negative (no-tool) scenario: reward answering cleanly without spurious tool calls
        if not require_tool:
            if raw_tag_count == 0 and len(final_text.strip()) >= 8:
                return 1.0
            return 0.2 if final_text.strip() else 0.0

        # 1. Tool format & validity (0.30)
        if parsed and len(parsed) == raw_tag_count and all(n in self._valid_tools for n in called_names):
            fmt_score = 1.0
        elif parsed and all(n in self._valid_tools for n in called_names):
            fmt_score = 0.6
        elif parsed:
            fmt_score = 0.3
        else:
            fmt_score = 0.0

        # 2. Tool selection (0.20)
        if expected_tools:
            hits = sum(1 for t in expected_tools if t in called_names)
            sel_score = hits / len(expected_tools)
        else:
            sel_score = 1.0 if parsed else 0.0

        # 3. Final answer correctness (0.50)
        if ref.get("task_type") or ref.get("vector") or ref.get("score") is not None:
            ans_score = float(self._cyber.verify(final_text, ref))
        elif ref.get("expected_keywords"):
            kws = [str(k).lower() for k in ref["expected_keywords"] if str(k).strip()]
            ft_low = final_text.lower()
            ans_score = sum(1 for k in kws if k in ft_low) / len(kws) if kws else 0.0
        elif ref.get("expected") is not None:
            ans_score = float(self._cyber.verify(final_text, ref["expected"]))
        else:
            ans_score = 1.0 if len(final_text.strip()) >= 12 else 0.0

        return round(0.30 * fmt_score + 0.20 * sel_score + 0.50 * ans_score, 4)
