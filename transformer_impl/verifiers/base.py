from typing import Any

VERIFIER_REGISTRY: dict[str, type] = {}


def register_verifier(name: str):
    def decorator(cls):
        VERIFIER_REGISTRY[name] = cls
        return cls
    return decorator


def get_verifier(name: str, config: dict | None = None) -> "BaseVerifier":
    if name not in VERIFIER_REGISTRY:
        raise ValueError(f"Unknown verifier: {name}. Available: {list(VERIFIER_REGISTRY.keys())}")
    return VERIFIER_REGISTRY[name](config=config)


class BaseVerifier:
    def __init__(self, config: dict | None = None):
        self.config = config or {}

    def verify(self, completion: str, reference: Any = None) -> float:
        raise NotImplementedError
