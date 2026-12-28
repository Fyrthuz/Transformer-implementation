import re
import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Iterator
import torch
from .kv_cache import ModelCache
from .calculator import safe_eval_math_expr

_CALC_TRIGGER_RE = re.compile(r"<<([0-9\s+\-*/().%]+)=$")


@dataclass
class GenerationRequest:
    request_id: str
    prompt_ids: list[int]
    max_new_tokens: int = 64
    temperature: float = 0.7
    top_k: int | None = None
    top_p: float | None = None
    repetition_penalty: float = 1.0
    eos_token_id: int | None = None
    num_loops: int | None = None
    enable_calculator: bool = False
    enable_tools: bool = False
    tool_registry: object | None = None
    max_tool_calls: int = 4
    tool_calls_used: int = 0
    _last_tool_scan_len: int = 0
    generated_ids: list[int] = field(default_factory=list)
    pending_injected: deque[int] = field(default_factory=deque)
    finished: bool = False
    cache: ModelCache | None = None
    last_logits: torch.Tensor | None = None


class InferenceEngine:
    """Iteration-level Continuous Batching Engine with per-request KV/state cache.

    Schedules waiting requests into active decode slots immediately as older
    requests finish, avoiding head-of-line blocking across heterogeneous prompt
    and output lengths.
    """

    def __init__(
        self,
        model,
        tokenizer=None,
        device: str | torch.device = "cpu",
        max_batch_size: int = 16,
        max_batch_tokens: int = 4096,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.max_batch_size = max_batch_size
        self.max_batch_tokens = max_batch_tokens
        self.waiting: deque[GenerationRequest] = deque()
        self.active: list[GenerationRequest] = []
        self.completed: dict[str, GenerationRequest] = {}
        self._lock = threading.Lock()

    def add_request(
        self,
        prompt_ids: list[int] | None = None,
        prompt: str | None = None,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        num_loops: int | None = None,
        enable_calculator: bool = False,
        enable_tools: bool = False,
        tool_registry: object | None = None,
        max_tool_calls: int = 4,
        request_id: str | None = None,
    ) -> str:
        if prompt_ids is None:
            if prompt is None or self.tokenizer is None:
                raise ValueError("Provide either prompt_ids or (prompt + tokenizer)")
            prompt_ids = self.tokenizer.encode(prompt)
        if not prompt_ids:
            prompt_ids = [0]
        req_id = request_id or str(uuid.uuid4())
        req = GenerationRequest(
            request_id=req_id,
            prompt_ids=list(prompt_ids),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=eos_token_id,
            num_loops=num_loops,
            enable_calculator=enable_calculator,
            enable_tools=enable_tools,
            tool_registry=tool_registry,
            max_tool_calls=max_tool_calls,
        )
        with self._lock:
            self.waiting.append(req)
        return req_id

    @torch.no_grad()
    def _prefill_request(self, req: GenerationRequest) -> int:
        self.model.eval()
        max_ctx = min(2048, self.model.cfg.model.position.max_len)
        cond = req.prompt_ids[-max_ctx:]
        inp = torch.tensor([cond], dtype=torch.long, device=self.device)
        mask = self.model.generate_causal_mask(inp.size(1), self.device)
        logits, cache = self.model(inp, mask=mask, use_cache=True, num_loops=req.num_loops)
        req.cache = cache
        next_id = self.model._sample_next_token(
            logits[:, -1, :].clone(),
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            generated=inp,
            repetition_penalty=req.repetition_penalty,
        ).item()
        req.generated_ids.append(next_id)
        self._maybe_inject_calculator(req)
        self._maybe_inject_tool_call(req)
        return next_id

    @torch.no_grad()
    def _maybe_inject_calculator(self, req: GenerationRequest) -> None:
        """Tool-Integrated Reasoning (TIR): if generated text ends with `<<expr=`,
        evaluate safely in Python and queue exact `{val}>>` tokens into the stream & KV cache.
        """
        if not req.enable_calculator or self.tokenizer is None or req.pending_injected:
            return
        if len(req.generated_ids) >= req.max_new_tokens:
            return
        tail_ids = req.generated_ids[-32:]
        tail_text = self.tokenizer.decode(tail_ids)
        m = _CALC_TRIGGER_RE.search(tail_text)
        if not m:
            return
        val = safe_eval_math_expr(m.group(1))
        if val is None:
            return
        inject_ids = self.tokenizer.encode(f"{val}>>")
        if not inject_ids:
            return
        remaining = max(0, req.max_new_tokens - len(req.generated_ids))
        inject_ids = inject_ids[:remaining]
        if inject_ids:
            req.pending_injected.extend(inject_ids)

    @torch.no_grad()
    def _maybe_inject_tool_call(self, req: GenerationRequest) -> None:
        """Agentic TIR: when generated text closes `</tool_call>`, execute in the sandbox
        ToolRegistry and queue exact `<tool_response>...</tool_response>` tokens into the KV stream.
        """
        if not req.enable_tools or self.tokenizer is None or req.pending_injected:
            return
        if req.tool_calls_used >= req.max_tool_calls:
            return
        if len(req.generated_ids) >= req.max_new_tokens:
            return
        suffix_ids = req.generated_ids[req._last_tool_scan_len:]
        if not suffix_ids:
            return
        suffix_text = self.tokenizer.decode(suffix_ids)
        if "</tool_call>" not in suffix_text:
            return
        from transformer_impl.agents.protocol import parse_tool_calls, format_tool_response
        from transformer_impl.agents.tools import build_default_cyber_registry

        calls = parse_tool_calls(suffix_text)
        if not calls:
            return
        tc = calls[-1]
        registry = req.tool_registry if req.tool_registry is not None else build_default_cyber_registry()
        req.tool_registry = registry
        result = registry.execute(tc["name"], tc["arguments"])
        resp_block = "\n" + format_tool_response(tc["name"], result) + "\n"
        inject_ids = self.tokenizer.encode(resp_block)
        if not inject_ids:
            return
        remaining = max(0, req.max_new_tokens - len(req.generated_ids))
        inject_ids = inject_ids[:remaining]
        if inject_ids:
            req.pending_injected.extend(inject_ids)
            req.tool_calls_used += 1
            req._last_tool_scan_len = len(req.generated_ids) + len(inject_ids)

    @torch.no_grad()
    def _decode_request(self, req: GenerationRequest) -> int:
        self.model.eval()
        max_ctx = min(2048, self.model.cfg.model.position.max_len)
        last_tok = torch.tensor([[req.generated_ids[-1]]], dtype=torch.long, device=self.device)
        if req.cache is not None and req.cache.seq_len >= max_ctx:
            full = (req.prompt_ids + req.generated_ids)[-max_ctx:]
            inp = torch.tensor([full], dtype=torch.long, device=self.device)
            mask = self.model.generate_causal_mask(inp.size(1), self.device)
            logits, cache = self.model(inp, mask=mask, use_cache=True, num_loops=req.num_loops)
            req.cache = cache
        else:
            logits, cache = self.model(
                last_tok, mask=None, past_key_values=req.cache, use_cache=True, num_loops=req.num_loops,
            )
            req.cache = cache
        if req.pending_injected:
            next_id = req.pending_injected.popleft()
            req.generated_ids.append(next_id)
            return next_id
        history = torch.tensor([req.prompt_ids + req.generated_ids], dtype=torch.long, device=self.device)
        next_id = self.model._sample_next_token(
            logits[:, -1, :].clone(),
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            generated=history,
            repetition_penalty=req.repetition_penalty,
        ).item()
        req.generated_ids.append(next_id)
        self._maybe_inject_calculator(req)
        self._maybe_inject_tool_call(req)
        return next_id

    def _check_finished(self, req: GenerationRequest, tok_id: int) -> bool:
        if len(req.generated_ids) >= req.max_new_tokens:
            req.finished = True
        elif req.eos_token_id is not None and tok_id == req.eos_token_id:
            req.finished = True
        return req.finished

    def step(self) -> list[tuple[str, int | None, bool]]:
        """Run one scheduler iteration: admit waiting requests, prefill new ones, decode active ones."""
        with self._lock:
            return self._step_locked()

    def _step_locked(self) -> list[tuple[str, int | None, bool]]:
        results: list[tuple[str, int | None, bool]] = []

        # 1. Decode currently active requests first (frees slots early)
        still_active: list[GenerationRequest] = []
        for req in self.active:
            tok = self._decode_request(req)
            done = self._check_finished(req, tok)
            results.append((req.request_id, tok, done))
            if done:
                req.cache = None
                self.completed[req.request_id] = req
            else:
                still_active.append(req)
        self.active = still_active

        # 2. Admit & prefill waiting requests into available slots
        while self.waiting and len(self.active) < self.max_batch_size:
            active_tokens = sum(len(r.prompt_ids) + len(r.generated_ids) for r in self.active)
            nxt = self.waiting[0]
            if self.active and (active_tokens + len(nxt.prompt_ids) > self.max_batch_tokens):
                break
            req = self.waiting.popleft()
            tok = self._prefill_request(req)
            done = self._check_finished(req, tok)
            results.append((req.request_id, tok, done))
            if done:
                req.cache = None
                self.completed[req.request_id] = req
            else:
                self.active.append(req)

        return results

    def has_pending(self) -> bool:
        return bool(self.waiting or self.active)

    def generate_batch(self, prompts: list[str] | list[list[int]], **kwargs) -> list[GenerationRequest]:
        req_ids = []
        for p in prompts:
            if isinstance(p, str):
                req_ids.append(self.add_request(prompt=p, **kwargs))
            else:
                req_ids.append(self.add_request(prompt_ids=p, **kwargs))
        while True:
            with self._lock:
                pending = self.has_pending()
                if pending:
                    self._step_locked()
            if not pending:
                break
        with self._lock:
            return [self.completed.pop(rid) for rid in req_ids]

    def _cleanup_request(self, rid: str) -> None:
        with self._lock:
            self.waiting = deque(r for r in self.waiting if r.request_id != rid)
            kept_active = []
            for r in self.active:
                if r.request_id == rid:
                    r.cache = None
                else:
                    kept_active.append(r)
            self.active = kept_active
            done_req = self.completed.pop(rid, None)
            if done_req is not None:
                done_req.cache = None

    def stream_request(self, prompt: str | None = None, prompt_ids: list[int] | None = None, **kwargs) -> Iterator[tuple[int, str, bool]]:
        rid = self.add_request(prompt=prompt, prompt_ids=prompt_ids, **kwargs)
        eos_id = kwargs.get("eos_token_id")
        pad_id = getattr(self.tokenizer, "pad_token_id", None) if self.tokenizer is not None else None
        emitted_ids: list[int] = []
        prev_text = ""
        try:
            while True:
                with self._lock:
                    if not self.has_pending():
                        break
                    updates = self._step_locked()
                for u_id, tok_id, done in updates:
                    if u_id == rid:
                        piece = ""
                        if self.tokenizer is not None and tok_id is not None:
                            if tok_id != eos_id and (pad_id is None or tok_id != pad_id):
                                emitted_ids.append(tok_id)
                                curr_text = self.tokenizer.decode(emitted_ids)
                                # Guard against replacement char at end of partial multi-byte UTF-8 sequence
                                if len(curr_text) >= len(prev_text) and not curr_text.endswith("\ufffd"):
                                    piece = curr_text[len(prev_text):]
                                    prev_text = curr_text
                        yield tok_id, piece, done
                        if done:
                            if self.tokenizer is not None and emitted_ids:
                                final_text = self.tokenizer.decode(emitted_ids)
                                if len(final_text) > len(prev_text):
                                    yield tok_id, final_text[len(prev_text):], True
                            return
                with self._lock:
                    still_present = (
                        any(r.request_id == rid for r in self.waiting)
                        or any(r.request_id == rid for r in self.active)
                        or rid in self.completed
                    )
                if not still_present:
                    break
        finally:
            self._cleanup_request(rid)
