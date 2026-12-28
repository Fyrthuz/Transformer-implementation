from typing import Any
from .base import BaseVerifier, register_verifier, get_verifier


@register_verifier("composite")
class CompositeVerifier(BaseVerifier):
    """Weighted combination of multiple registered verifiers.

    Config example:
        {"verifiers": [{"name": "math", "weight": 0.8}, {"name": "format", "weight": 0.2}]}
    """

    def __init__(self, config: dict | None = None):
        super().__init__(config=config)
        specs = self.config.get("verifiers", [{"name": "math", "weight": 0.8}, {"name": "format", "weight": 0.2}])
        self.items = [
            (get_verifier(s["name"], s.get("config")), float(s.get("weight", 1.0)))
            for s in specs
        ]

    def verify(self, completion: str, reference: Any = None) -> float:
        total = 0.0
        w_sum = 0.0
        for v, w in self.items:
            total += w * v.verify(completion, reference)
            w_sum += w
        return total / w_sum if w_sum > 0 else 0.0
