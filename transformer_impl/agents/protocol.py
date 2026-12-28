"""Tool-calling text protocol markers, formatters, and parsers (vocab-compatible, no resizing)."""
import json
import re
from typing import Any

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
TOOL_RESP_OPEN = "<tool_response>"
TOOL_RESP_CLOSE = "</tool_response>"

_RE_TOOL_CALL = re.compile(
    re.escape(TOOL_CALL_OPEN) + r"\s*(.*?)\s*" + re.escape(TOOL_CALL_CLOSE),
    re.DOTALL,
)
_RE_TOOL_RESP = re.compile(
    re.escape(TOOL_RESP_OPEN) + r"\s*(.*?)\s*" + re.escape(TOOL_RESP_CLOSE),
    re.DOTALL,
)


def format_tool_call(name: str, arguments: dict[str, Any] | None = None) -> str:
    payload = {"name": str(name), "arguments": arguments if isinstance(arguments, dict) else {}}
    return f"{TOOL_CALL_OPEN}{json.dumps(payload, ensure_ascii=False)}{TOOL_CALL_CLOSE}"


def format_tool_response(name: str, result: Any) -> str:
    payload = {"name": str(name), "result": result}
    return f"{TOOL_RESP_OPEN}{json.dumps(payload, ensure_ascii=False)}{TOOL_RESP_CLOSE}"


def count_raw_tool_call_tags(text: str) -> int:
    if not text:
        return 0
    return len(_RE_TOOL_CALL.findall(text))


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Extract well-formed `<tool_call>{"name": ..., "arguments": ...}</tool_call>` calls."""
    if not text:
        return []
    calls: list[dict[str, Any]] = []
    for raw in _RE_TOOL_CALL.findall(text):
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        name = obj.get("name")
        args = obj.get("arguments", {})
        if isinstance(name, str) and name.strip() and isinstance(args, dict):
            calls.append({"name": name.strip(), "arguments": args})
    return calls


def strip_tool_blocks(text: str) -> str:
    """Remove `<tool_call>...</tool_call>` and `<tool_response>...</tool_response>` blocks."""
    if not text:
        return ""
    cleaned = _RE_TOOL_CALL.sub("", text)
    cleaned = _RE_TOOL_RESP.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()
