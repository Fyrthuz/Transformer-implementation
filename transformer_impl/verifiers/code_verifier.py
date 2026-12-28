import ast
import re
import subprocess
import sys
from typing import Any
from .base import BaseVerifier, register_verifier


def extract_python_code(text: str) -> str:
    """Extract Python code from markdown fenced blocks, or return stripped text."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


@register_verifier("code")
class CodeVerifier(BaseVerifier):
    """Sandboxed Python execution verifier for code tasks (e.g., MBPP).

    Runs generated code + unit tests in an isolated subprocess with strict
    timeout and resource limits (CPU time + virtual memory cap).
    Returns:
      - 0.0 if syntax error or no code
      - 0.1 if syntactically valid but tests fail / timeout
      - 0.1 + 0.9 * (passed / total) when running individual assertions
      - 1.0 if all tests pass
    """

    def verify(self, completion: str, reference: Any = None) -> float:
        code = extract_python_code(completion)
        if not code:
            return 0.0
        try:
            ast.parse(code)
        except SyntaxError:
            return 0.0

        tests = []
        if isinstance(reference, (list, tuple)):
            tests = [str(t) for t in reference if str(t).strip()]
        elif isinstance(reference, str) and reference.strip():
            tests = [reference.strip()]

        if not tests:
            return 0.1

        timeout_s = float(self.config.get("timeout", 5.0))
        mem_mb = int(self.config.get("memory_limit_mb", 512))

        # Run each test with resource caps inside an isolated Python (-I) subprocess
        harness = f"""
import resource, sys
try:
    resource.setrlimit(resource.RLIMIT_CPU, ({max(1, int(timeout_s))}, {max(1, int(timeout_s))}))
    resource.setrlimit(resource.RLIMIT_AS, ({mem_mb * 1024 * 1024}, {mem_mb * 1024 * 1024}))
except Exception:
    pass

ns = {{}}
exec({code!r}, ns)
tests = {tests!r}
passed = 0
for t in tests:
    try:
        exec(t, ns)
        passed += 1
    except Exception:
        pass
print(f"__PASSED__:{{passed}}/{{len(tests)}}")
"""
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            m = re.search(r"__PASSED__:(\d+)/(\d+)", proc.stdout)
            if m:
                passed, total = int(m.group(1)), int(m.group(2))
                if total == 0:
                    return 0.1
                if passed == total:
                    return 1.0
                return 0.1 + 0.9 * (passed / total)
            return 0.1
        except (subprocess.TimeoutExpired, Exception):
            return 0.1
