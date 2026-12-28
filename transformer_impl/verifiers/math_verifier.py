import re
from fractions import Fraction
from typing import Any
from .base import BaseVerifier, register_verifier


def _extract_boxed(text: str) -> str | None:
    """Extract content inside the last \\boxed{...}, handling nested braces."""
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    start = idx + len(marker)
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth == 0:
        return text[start:i - 1].strip()
    return None


def extract_math_answer(text: str) -> str | None:
    boxed = _extract_boxed(text)
    if boxed is not None:
        return boxed
    m = re.search(r"####\s*([^\n]+)", text)
    if m:
        return m.group(1).strip()
    m_ans = re.search(r"(?:final answer|answer)\s*(?:is|:)\s*([^\n.,]+)", text, re.IGNORECASE)
    if m_ans:
        return m_ans.group(1).strip()
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", text)
    return nums[-1] if nums else None


def _normalize_math_str(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    # Convert \frac{a}{b} -> (a)/(b)
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\dfrac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\left|\\right", "", s)
    return s.strip()


def _try_numeric_equal(a: str, b: str, tol: float = 1e-6) -> bool | None:
    # Try optional sympy first for symbolic equivalence
    try:
        import sympy
        expr_a = sympy.sympify(a.replace("^", "**"))
        expr_b = sympy.sympify(b.replace("^", "**"))
        diff = sympy.simplify(expr_a - expr_b)
        if diff == 0:
            return True
        if diff.is_number:
            return abs(complex(diff.evalf())) <= tol
    except Exception:
        pass

    # Pure-Python safe Fraction / float fallback
    def _parse(val: str) -> Fraction | float | None:
        v = val.strip()
        if re.fullmatch(r"\(?-?\d+\)?/\(?-?\d+\)?", v):
            v_clean = v.replace("(", "").replace(")", "")
            num, den = v_clean.split("/")
            if int(den) != 0:
                return Fraction(int(num), int(den))
        try:
            return float(v)
        except ValueError:
            return None

    pa, pb = _parse(a), _parse(b)
    if pa is not None and pb is not None:
        return abs(float(pa) - float(pb)) <= tol
    return None


@register_verifier("math")
class MathVerifier(BaseVerifier):
    """Symbolic & numeric math verifier supporting \\boxed{}, ####, fractions, and sympy."""

    def verify(self, completion: str, reference: Any = None) -> float:
        if reference is None:
            return 0.0
        pred_raw = extract_math_answer(completion)
        if pred_raw is None:
            return 0.0
        pred = _normalize_math_str(pred_raw)
        ref = _normalize_math_str(str(reference))
        if pred == ref:
            return 1.0
        eq = _try_numeric_equal(pred, ref)
        return 1.0 if eq else 0.0


@register_verifier("exact_match")
class ExactMatchVerifier(BaseVerifier):
    """Backward-compatible last-number exact match verifier."""

    def verify(self, completion: str, reference: Any = None) -> float:
        if reference is None:
            return 0.0
        numbers = re.findall(r"-?\d+\.?\d*", completion)
        predicted = numbers[-1] if numbers else None
        if predicted is not None and str(predicted) == str(reference):
            return 1.0
        return 0.0


def _score_process_steps(text: str) -> tuple[int, int]:
    """Count (correct_steps, total_steps) from `<<expr=val>>` and `a op b = c` equations."""
    from transformer_impl.inference.calculator import safe_eval_math_expr

    m_think = re.search(r"<think>([\s\S]*?)</think>", text)
    region = m_think.group(1) if m_think else text

    checks: list[tuple[str, str]] = []
    # 1. Explicit TIR calculator traces: <<expr=val>>
    for expr, claimed in re.findall(r"<<([^=<>]+)=([^<>]+)>>", region):
        checks.append((expr.strip(), claimed.strip()))

    # Remove <<...>> spans so we don't double-count the same equation
    stripped = re.sub(r"<<[^<>]*>>", " ", region)
    # 2. Inline binary arithmetic equations: e.g. `14 + 6 = 20` or `12 * 3 = 36`
    for expr, claimed in re.findall(
        r"(?<![A-Za-z0-9_.])(-?\d+(?:\.\d+)?\s*[+\-*/%]\s*-?\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)",
        stripped,
    ):
        checks.append((expr.strip(), claimed.strip()))

    correct = 0
    total = 0
    for expr, claimed in checks:
        expected = safe_eval_math_expr(expr)
        if expected is None:
            continue
        total += 1
        eq = _try_numeric_equal(_normalize_math_str(expected), _normalize_math_str(claimed))
        if eq:
            correct += 1
    return correct, total


@register_verifier("process_math")
class ProcessMathVerifier(BaseVerifier):
    """Dense process-reward math verifier for GRPO.

    Combines:
      - Final answer accuracy (`0.55` weight) via `MathVerifier`
      - Step-by-step arithmetic correctness (`0.45` weight) across `<<expr=val>>`
        and inline `a op b = c` equations inside `<think>...</think>`.
    Gives informative non-zero gradients even when the final answer misses.
    """

    def __init__(self, config: dict | None = None, final_weight: float = 0.55, process_weight: float = 0.45):
        cfg = config or {}
        self.final_weight = float(cfg.get("final_weight", final_weight))
        self.process_weight = float(cfg.get("process_weight", process_weight))
        self._math = MathVerifier()

    def verify(self, completion: str, reference: Any = None) -> float:
        final_score = self._math.verify(completion, reference)
        correct_steps, total_steps = _score_process_steps(completion)
        process_score = (correct_steps / total_steps) if total_steps > 0 else 0.0
        return self.final_weight * final_score + self.process_weight * process_score
