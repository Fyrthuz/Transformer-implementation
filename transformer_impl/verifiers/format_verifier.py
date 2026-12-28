import re
from typing import Any
from .base import BaseVerifier, register_verifier


@register_verifier("format")
class FormatVerifier(BaseVerifier):
    """Checks reasoning tag formatting (<think>...</think> or <thinking>...</thinking>) and numeric answer."""

    def verify(self, completion: str, reference: Any = None) -> float:
        score = 0.0
        has_thinking = (
            ("<thinking>" in completion and "</thinking>" in completion)
            or ("<think>" in completion and "</think>" in completion)
        )
        if has_thinking:
            score += 0.5
        if re.search(r"\\boxed\{.*\}|-?\d+\.?\d*", completion):
            score += 0.5
        return score
