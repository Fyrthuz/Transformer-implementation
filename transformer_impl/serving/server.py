import json
import time
import uuid
from typing import Any
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from transformer_impl.inference.engine import InferenceEngine


class CompletionRequest(BaseModel):
    model: str = "transformer-impl"
    prompt: str
    max_tokens: int = Field(default=64, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=5.0)
    top_k: int | None = None
    top_p: float | None = None
    repetition_penalty: float = 1.0
    stream: bool = False
    num_loops: int | None = None
    enable_calculator: bool = True


class ChatMessage(BaseModel):
    role: str
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    model: str = "transformer-impl"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=64, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=5.0)
    top_k: int | None = None
    top_p: float | None = None
    repetition_penalty: float = 1.0
    stream: bool = False
    num_loops: int | None = None
    enable_calculator: bool = True
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    enable_tools: bool = False
    max_tool_calls: int = Field(default=4, ge=1, le=12)
    tool_pack: str = "cyber"


def _format_tools_header(tools: list[dict[str, Any]] | None, tool_choice: str | dict[str, Any] | None = None) -> str | None:
    if not tools or tool_choice == "none":
        return None
    items = []
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        params = fn.get("parameters") or {}
        props = ",".join((params.get("properties") or {}).keys()) if isinstance(params, dict) else ""
        items.append(f"{name}({props})")
    return (
        "System: Tools: " + "; ".join(items)
        + '. Call: <tool_call>{"name":"<tool>","arguments":{...}}</tool_call>'
    )


def _format_chat_prompt(
    messages: list[ChatMessage],
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
) -> str:
    """Format chat messages matching the training template (`User: ...\nAssistant:\n`),
    including OpenAI `tools`, assistant `tool_calls`, and `role="tool"` responses.
    """
    from transformer_impl.agents.protocol import format_tool_call, format_tool_response

    parts = []
    tools_hdr = _format_tools_header(tools, tool_choice=tool_choice)
    if tools_hdr:
        parts.append(tools_hdr)
    for m in messages:
        role = m.role.strip().lower()
        content = (m.content or "").strip()
        if role == "tool":
            parts.append(format_tool_response(m.name or "tool", content))
        elif role == "assistant":
            segs = []
            if content:
                segs.append(content)
            if m.tool_calls:
                for tc in m.tool_calls:
                    fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                    t_name = str(fn.get("name") or "")
                    t_args = fn.get("arguments", {})
                    if isinstance(t_args, str):
                        try:
                            t_args = json.loads(t_args)
                        except Exception:
                            t_args = {}
                    if t_name:
                        segs.append(format_tool_call(t_name, t_args))
            if segs:
                parts.append("Assistant:\n" + "\n".join(segs))
        elif role == "system" and content:
            parts.append(f"System: {content}")
        elif content:
            parts.append(f"User: {content}")
    parts.append("Assistant:\n")
    return "\n".join(parts)


def _decode_clean(tokenizer, token_ids: list[int]) -> str:
    """Decode generated token IDs stripping <eos>/<pad> while keeping <think>/</think>."""
    if tokenizer is None:
        return ""
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    clean_ids = [
        tid for tid in token_ids
        if (eos_id is None or tid != eos_id) and (pad_id is None or tid != pad_id)
    ]
    text = tokenizer.decode(clean_ids)
    return text.replace("<eos>", "").replace("<pad>", "")


def _build_chat_ui_html(model_name: str) -> str:
    safe_name = (
        model_name.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_name} — Mini-ChatGPT Demo</title>
<style>
  :root {{
    --bg: #0f1117;
    --panel: #161922;
    --panel-2: #1e2230;
    --border: #2a2f42;
    --text: #eef1f7;
    --muted: #98a2b8;
    --accent: #6c8cff;
    --accent-2: #4f6ef7;
    --think-bg: #171b28;
    --think-border: #3a4263;
    --ok: #34d399;
    --warn: #fbbf24;
    --err: #f87171;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; height: 100%;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    font-size: 14.5px; line-height: 1.55;
  }}
  .app {{ display: flex; height: 100vh; overflow: hidden; }}
  aside {{
    width: 280px; min-width: 260px; background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex; flex-direction: column; padding: 16px; gap: 16px;
    overflow-y: auto;
  }}
  .brand {{
    display: flex; flex-direction: column; gap: 4px;
    padding-bottom: 12px; border-bottom: 1px solid var(--border);
  }}
  .brand h1 {{ margin: 0; font-size: 16px; font-weight: 650; letter-spacing: -0.01em; }}
  .brand .sub {{ font-size: 12px; color: var(--muted); word-break: break-word; }}
  .status-pill {{
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 12px; color: var(--muted);
    background: var(--panel-2); border: 1px solid var(--border);
    border-radius: 999px; padding: 4px 10px; width: fit-content;
  }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; background: var(--warn); }}
  .dot.ok {{ background: var(--ok); box-shadow: 0 0 8px rgba(52,211,153,0.6); }}
  .dot.err {{ background: var(--err); }}
  .btn {{
    background: var(--panel-2); color: var(--text);
    border: 1px solid var(--border); border-radius: 8px;
    padding: 9px 12px; cursor: pointer; font-size: 13.5px; font-weight: 500;
    transition: background 0.15s, border-color 0.15s;
  }}
  .btn:hover {{ background: #262b3d; border-color: #3c4460; }}
  .btn.primary {{ background: var(--accent-2); border-color: var(--accent); color: #fff; }}
  .btn.primary:hover {{ background: var(--accent); }}
  .btn:disabled {{ opacity: 0.5; cursor: not-allowed; }}
  .control-group {{ display: flex; flex-direction: column; gap: 12px; }}
  .ctrl {{ display: flex; flex-direction: column; gap: 4px; }}
  .ctrl label {{
    display: flex; justify-content: space-between;
    font-size: 12.5px; color: var(--muted);
  }}
  .ctrl label span.val {{ color: var(--text); font-variant-numeric: tabular-nums; font-weight: 600; }}
  .ctrl input[type="range"] {{ width: 100%; accent-color: var(--accent); }}
  .ctrl .hint {{ font-size: 11px; color: #75809a; }}
  .section-title {{
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em;
    color: #7c87a3; font-weight: 650; margin-bottom: 2px;
  }}
  .links {{
    margin-top: auto; padding-top: 12px; border-top: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 6px; font-size: 12px; color: var(--muted);
  }}
  .links a {{ color: var(--accent); text-decoration: none; }}
  .links a:hover {{ text-decoration: underline; }}

  main {{ flex: 1; display: flex; flex-direction: column; min-width: 0; position: relative; }}
  .chat-scroll {{
    flex: 1; overflow-y: auto; padding: 28px 20px 24px;
    display: flex; flex-direction: column; gap: 18px;
  }}
  .welcome {{
    margin: auto; max-width: 680px; text-align: center;
    display: flex; flex-direction: column; align-items: center; gap: 18px;
  }}
  .welcome h2 {{ margin: 0; font-size: 26px; font-weight: 700; letter-spacing: -0.02em; }}
  .welcome p {{ margin: 0; color: var(--muted); max-width: 520px; }}
  .chips {{
    display: grid; grid-template-columns: repeat(2, minmax(220px, 1fr));
    gap: 10px; width: 100%;
  }}
  .chip {{
    text-align: left; background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 14px; color: var(--text); cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
  }}
  .chip:hover {{ border-color: var(--accent); background: var(--panel-2); }}
  .chip .tag {{ font-size: 11px; color: var(--accent); font-weight: 600; display: block; margin-bottom: 3px; }}
  .chip .prompt {{ font-size: 13px; color: var(--muted); }}

  .msg-row {{ display: flex; max-width: 820px; width: 100%; margin: 0 auto; gap: 12px; }}
  .msg-row.user {{ justify-content: flex-end; }}
  .avatar {{
    width: 30px; height: 30px; border-radius: 8px; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center;
    font-size: 13px; font-weight: 700;
    background: var(--panel-2); border: 1px solid var(--border); color: var(--accent);
  }}
  .bubble {{
    padding: 12px 16px; border-radius: 14px; max-width: 100%;
    white-space: pre-wrap; word-wrap: break-word;
  }}
  .msg-row.user .bubble {{
    background: var(--accent-2); color: #fff; border-bottom-right-radius: 4px;
    max-width: 78%;
  }}
  .msg-row.assistant .bubble {{
    background: var(--panel); border: 1px solid var(--border); border-bottom-left-radius: 4px;
    flex: 1;
  }}
  details.think-box {{
    background: var(--think-bg); border: 1px solid var(--think-border);
    border-radius: 10px; margin-bottom: 10px; overflow: hidden;
  }}
  details.think-box summary {{
    cursor: pointer; padding: 7px 12px; font-size: 12.5px; color: #b8c4ea;
    font-weight: 600; user-select: none; list-style: none;
    display: flex; align-items: center; gap: 8px;
  }}
  details.think-box summary::-webkit-details-marker {{ display: none; }}
  details.think-box .think-body {{
    padding: 8px 12px 10px; border-top: 1px solid var(--think-border);
    color: #aab4d0; font-size: 13px; white-space: pre-wrap;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .meta-bar {{
    margin-top: 8px; font-size: 11.5px; color: #7e88a6;
    display: flex; gap: 12px; font-variant-numeric: tabular-nums;
  }}
  .answer-body {{
    color: var(--text);
    white-space: pre-wrap;
    word-break: break-word;
  }}
  .answer-body pre {{
    background: #0c0e14; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 12px; overflow-x: auto; font-size: 13px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .answer-body code {{
    background: #23283a; padding: 1px 5px; border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.92em;
  }}
  .answer-body pre code {{ background: transparent; padding: 0; }}
  .composer {{
    border-top: 1px solid var(--border); background: var(--panel);
    padding: 14px 20px;
  }}
  .composer-inner {{
    max-width: 820px; margin: 0 auto; display: flex; gap: 10px; align-items: flex-end;
  }}
  textarea {{
    flex: 1; resize: none; background: var(--bg); color: var(--text);
    border: 1px solid var(--border); border-radius: 12px;
    padding: 11px 14px; font-family: inherit; font-size: 14.5px;
    min-height: 46px; max-height: 180px; outline: none;
  }}
  textarea:focus {{ border-color: var(--accent); }}
  .cursor {{
    display: inline-block; width: 7px; height: 14px; background: var(--accent);
    vertical-align: text-bottom; margin-left: 2px; animation: blink 0.9s infinite;
  }}
  @keyframes blink {{ 0%, 49% {{ opacity: 1; }} 50%, 100% {{ opacity: 0.15; }} }}
  @media (max-width: 760px) {{
    aside {{ display: none; }}
    .chips {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<div class="app">
  <aside>
    <div class="brand">
      <h1>Mini-ChatGPT Demo</h1>
      <div class="sub" id="model-name">{safe_name}</div>
      <div class="status-pill"><span class="dot" id="status-dot"></span><span id="status-text">Checking server...</span></div>
    </div>

    <button class="btn primary" id="new-chat-btn">+ New Chat</button>

    <div class="control-group">
      <div class="section-title">Generation Controls</div>
      <div class="ctrl">
        <label><span>Temperature</span><span class="val" id="val-temp">0.70</span></label>
        <input type="range" id="ctrl-temp" min="0" max="1.5" step="0.05" value="0.7" />
      </div>
      <div class="ctrl">
        <label><span>Top-p</span><span class="val" id="val-topp">0.90</span></label>
        <input type="range" id="ctrl-topp" min="0.1" max="1.0" step="0.05" value="0.9" />
      </div>
      <div class="ctrl">
        <label><span>Max Tokens</span><span class="val" id="val-maxtok">192</span></label>
        <input type="range" id="ctrl-maxtok" min="32" max="512" step="16" value="192" />
      </div>
      <div class="ctrl">
        <label><span>Repetition Penalty</span><span class="val" id="val-rep">1.15</span></label>
        <input type="range" id="ctrl-rep" min="1.0" max="1.5" step="0.05" value="1.15" />
      </div>
      <div class="ctrl">
        <label><span>Looped Core Passes (num_loops)</span><span class="val" id="val-loops">2</span></label>
        <input type="range" id="ctrl-loops" min="1" max="6" step="1" value="2" />
        <span class="hint">Test-time compute scaling for LoopedTransformer</span>
      </div>
      <div class="ctrl" style="flex-direction:row;align-items:center;gap:8px;margin-top:4px;">
        <input type="checkbox" id="ctrl-calc" checked style="accent-color:var(--accent);width:15px;height:15px;" />
        <label for="ctrl-calc" style="color:var(--text);font-size:12.5px;cursor:pointer;">Symbolic Calculator (TIR)</label>
      </div>
    </div>

    <div class="links">
      <div class="section-title">API Endpoints</div>
      <a href="/docs" target="_blank">OpenAPI Docs (/docs)</a>
      <a href="/health" target="_blank">Health Check (/health)</a>
      <a href="/v1/models" target="_blank">Models (/v1/models)</a>
      <span>SSE Chat: <code>POST /v1/chat/completions</code></span>
    </div>
  </aside>

  <main>
    <div class="chat-scroll" id="chat-scroll">
      <div class="welcome" id="welcome">
        <h2>Looped Hybrid + mHC Mini-ChatGPT</h2>
        <p>Bilingual (EN+ES) Looped Hybrid + mHC Mini-ChatGPT trained with the 4-stage recipe (Pretrain → SFT → DPO → GRPO-R1) &amp; optional exact Symbolic Calculator (TIR).</p>
        <div class="chips">
          <button class="chip" data-prompt="¿Cuál es la capital de Colombia?">
            <span class="tag">Factual QA (ES)</span>
            <span class="prompt">¿Cuál es la capital de Colombia?</span>
          </button>
          <button class="chip" data-prompt="What is the capital of Japan and what continent is it in?">
            <span class="tag">Factual QA (EN)</span>
            <span class="prompt">What is the capital of Japan and what continent is it in?</span>
          </button>
          <button class="chip" data-prompt="Si una tienda vende 12 manzanas a 3 dólares cada una, ¿cuánto dinero gana?">
            <span class="tag">Math Reasoning (ES · TIR)</span>
            <span class="prompt">Si una tienda vende 12 manzanas a 3 dólares cada una, ¿cuánto dinero gana?</span>
          </button>
          <button class="chip" data-prompt="Compute (14 + 6) * 3 - 8">
            <span class="tag">Math Reasoning (EN · TIR)</span>
            <span class="prompt">Compute (14 + 6) * 3 - 8</span>
          </button>
        </div>
      </div>
    </div>

    <div class="composer">
      <div class="composer-inner" id="chat-form">
        <textarea id="prompt-input" rows="1" placeholder="Send a message... (Enter to send, Shift+Enter for newline)"></textarea>
        <button type="button" class="btn primary" id="send-btn">Send</button>
        <button type="button" class="btn" id="stop-btn" style="display:none;">Stop</button>
      </div>
    </div>
  </main>
</div>

<script>
(() => {{
'use strict';
const chatScroll = document.getElementById('chat-scroll');
const welcome = document.getElementById('welcome');
const input = document.getElementById('prompt-input');
const sendBtn = document.getElementById('send-btn');
const stopBtn = document.getElementById('stop-btn');
const newChatBtn = document.getElementById('new-chat-btn');
const statusDot = document.getElementById('status-dot');
const statusText = document.getElementById('status-text');
const modelNameEl = document.getElementById('model-name');

const sliders = [
  ['ctrl-temp', 'val-temp', v => Number(v).toFixed(2)],
  ['ctrl-topp', 'val-topp', v => Number(v).toFixed(2)],
  ['ctrl-maxtok', 'val-maxtok', v => v],
  ['ctrl-rep', 'val-rep', v => Number(v).toFixed(2)],
  ['ctrl-loops', 'val-loops', v => v],
];
for (const [id, vid, fmt] of sliders) {{
  const el = document.getElementById(id);
  const vel = document.getElementById(vid);
  const update = () => vel.textContent = fmt(el.value);
  el.addEventListener('input', update);
  update();
}}

let chatMessages = [];
let controller = null;
let currentModel = {json.dumps(model_name)};

async function checkStatus() {{
  try {{
    const [hRes, mRes] = await Promise.all([fetch('/health'), fetch('/v1/models')]);
    const h = await hRes.json();
    const m = await mRes.json();
    if (m.data && m.data[0] && m.data[0].id) {{
      currentModel = m.data[0].id;
      modelNameEl.textContent = currentModel;
    }}
    statusDot.className = h.status === 'ok' ? 'dot ok' : 'dot err';
    statusText.textContent = h.status === 'ok' ? 'Online · SSE Ready' : 'Degraded';
  }} catch (e) {{
    statusDot.className = 'dot err';
    statusText.textContent = 'Offline';
  }}
}}
checkStatus();

function escHtml(s) {{
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}}

function renderMarkdown(text) {{
  let s = escHtml(text);
  s = s.replace(/```([\\w-]*)\\n([\\s\\S]*?)```/g, '<pre><code>$2</code></pre>');
  s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
  s = s.replace(/\\*\\*([^*]+)\\*\\*/g, '<strong>$1</strong>');
  return s;
}}

function splitThink(raw) {{
  const start = raw.indexOf('<think>');
  if (start === -1) return {{ think: '', answer: raw, thinking: false, hasThink: false }};
  const end = raw.indexOf('</think>', start + 7);
  if (end === -1) {{
    return {{
      think: raw.slice(start + 7).trimStart(),
      answer: raw.slice(0, start).trim(),
      thinking: true,
      hasThink: true,
    }};
  }}
  const before = raw.slice(0, start).trim();
  const after = raw.slice(end + 8).trimStart();
  return {{
    think: raw.slice(start + 7, end).trim(),
    answer: (before ? before + '\\n\\n' : '') + after,
    thinking: false,
    hasThink: true,
  }};
}}

function addUserMessage(content) {{
  if (welcome) welcome.style.display = 'none';
  const row = document.createElement('div');
  row.className = 'msg-row user';
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = content;
  row.appendChild(bubble);
  chatScroll.appendChild(row);
  chatScroll.scrollTop = chatScroll.scrollHeight;
}}

function addAssistantShell() {{
  if (welcome) welcome.style.display = 'none';
  const row = document.createElement('div');
  row.className = 'msg-row assistant';
  const avatar = document.createElement('div');
  avatar.className = 'avatar';
  avatar.textContent = 'AI';
  const bubble = document.createElement('div');
  bubble.className = 'bubble';

  const thinkBox = document.createElement('details');
  thinkBox.className = 'think-box';
  thinkBox.style.display = 'none';
  const thinkSummary = document.createElement('summary');
  const thinkBody = document.createElement('div');
  thinkBody.className = 'think-body';
  thinkBox.appendChild(thinkSummary);
  thinkBox.appendChild(thinkBody);

  const ansBody = document.createElement('div');
  ansBody.className = 'answer-body';
  const metaBar = document.createElement('div');
  metaBar.className = 'meta-bar';

  bubble.appendChild(thinkBox);
  bubble.appendChild(ansBody);
  bubble.appendChild(metaBar);
  row.appendChild(avatar);
  row.appendChild(bubble);
  chatScroll.appendChild(row);
  return {{ thinkBox, thinkSummary, thinkBody, ansBody, metaBar }};
}}

function resetChat() {{
  if (controller) controller.abort();
  controller = null;
  chatMessages = [];
  chatScroll.innerHTML = '';
  chatScroll.appendChild(welcome);
  welcome.style.display = 'flex';
  sendBtn.style.display = 'inline-block';
  stopBtn.style.display = 'none';
  input.focus();
}}

function processSseBlock(block, state, ui) {{
  const lines = block.split(/\\r?\\n/);
  for (const line of lines) {{
    if (!line.startsWith('data:')) continue;
    const data = line.slice(5).trim();
    if (!data || data === '[DONE]') continue;
    let obj;
    try {{
      obj = JSON.parse(data);
    }} catch (_) {{
      continue;
    }}
    const delta = obj?.choices?.[0]?.delta?.content || '';
    if (!delta) continue;
    state.raw += delta;
    state.chunks += 1;
    const s = splitThink(state.raw);
    if (s.hasThink) {{
      ui.thinkBox.style.display = 'block';
      ui.thinkBody.textContent = s.think;
      if (s.thinking) {{
        ui.thinkBox.open = true;
        ui.thinkSummary.textContent = '💭 Thinking...';
        state.wasThinking = true;
      }} else {{
        if (state.wasThinking) {{ ui.thinkBox.open = false; state.wasThinking = false; }}
        ui.thinkSummary.textContent = '💭 Reasoning trace (click to expand)';
      }}
    }}
    ui.ansBody.innerHTML = renderMarkdown(s.answer) + '<span class="cursor"></span>';
    chatScroll.scrollTop = chatScroll.scrollHeight;
  }}
}}

async function sendMessage(overrideText) {{
  const text = (typeof overrideText === 'string' ? overrideText : input.value).trim();
  if (!text || controller) return;
  input.value = '';
  input.style.height = 'auto';

  addUserMessage(text);
  chatMessages.push({{ role: 'user', content: text }});
  const ui = addAssistantShell();
  ui.ansBody.innerHTML = '<span style="color:var(--muted)">Generating...</span><span class="cursor"></span>';

  sendBtn.style.display = 'none';
  stopBtn.style.display = 'inline-block';
  controller = new AbortController();

  const payload = {{
    model: currentModel,
    messages: chatMessages,
    max_tokens: parseInt(document.getElementById('ctrl-maxtok').value, 10),
    temperature: parseFloat(document.getElementById('ctrl-temp').value),
    top_p: parseFloat(document.getElementById('ctrl-topp').value),
    repetition_penalty: parseFloat(document.getElementById('ctrl-rep').value),
    num_loops: parseInt(document.getElementById('ctrl-loops').value, 10),
    enable_calculator: Boolean(document.getElementById('ctrl-calc')?.checked),
    stream: true,
  }};

  const t0 = performance.now();
  const state = {{ raw: '', chunks: 0, wasThinking: false }};
  let errorMsg = '';

  try {{
    const res = await fetch('/v1/chat/completions', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify(payload),
      signal: controller.signal,
    }});
    if (!res.ok) throw new Error('HTTP ' + res.status);
    if (!res.body) throw new Error('Streaming response body unavailable');

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {{
      const {{ value, done }} = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, {{ stream: true }});
      const parts = buffer.split(/\\r?\\n\\r?\\n/);
      buffer = parts.pop() || '';
      for (const part of parts) {{
        processSseBlock(part, state, ui);
      }}
    }}
    buffer += decoder.decode();
    if (buffer.trim()) {{
      for (const part of buffer.split(/\\r?\\n\\r?\\n/)) {{
        processSseBlock(part, state, ui);
      }}
    }}
  }} catch (err) {{
    if (err && err.name !== 'AbortError') {{
      errorMsg = err.message || String(err);
    }}
  }} finally {{
    const elapsed = Math.max(0.05, (performance.now() - t0) / 1000);
    const s = splitThink(state.raw);
    if (s.hasThink) {{
      ui.thinkBox.style.display = 'block';
      ui.thinkBody.textContent = s.think;
      if (s.thinking || !s.answer.trim()) {{
        ui.thinkBox.open = true;
        ui.thinkSummary.textContent = s.thinking ? '💭 Reasoning trace (unclosed)' : '💭 Reasoning trace';
      }} else {{
        ui.thinkSummary.textContent = '💭 Reasoning trace (click to expand)';
        ui.thinkBox.open = false;
      }}
    }}
    if (errorMsg) {{
      const errHtml = `<div style="color:var(--err);margin-top:6px;">Error: ${{escHtml(errorMsg)}}</div>`;
      ui.ansBody.innerHTML = (s.answer ? renderMarkdown(s.answer) : '') + errHtml;
    }} else if (s.answer && s.answer.trim()) {{
      ui.ansBody.innerHTML = renderMarkdown(s.answer);
    }} else if (s.hasThink && s.think) {{
      ui.ansBody.innerHTML = '';
    }} else {{
      ui.ansBody.innerHTML = '<span style="color:var(--muted)">(empty response)</span>';
    }}
    ui.metaBar.textContent = `${{state.chunks}} chunks · ${{elapsed.toFixed(2)}}s · ${{(state.chunks / elapsed).toFixed(1)}} tok/s · loops=${{payload.num_loops}}`;
    if (state.raw) {{
      chatMessages.push({{ role: 'assistant', content: state.raw }});
    }}
    controller = null;
    sendBtn.style.display = 'inline-block';
    stopBtn.style.display = 'none';
    chatScroll.scrollTop = chatScroll.scrollHeight;
  }}
}}

newChatBtn.addEventListener('click', resetChat);
sendBtn.addEventListener('click', () => sendMessage());

document.querySelectorAll('.chip').forEach(btn => {{
  btn.addEventListener('click', () => sendMessage(btn.dataset.prompt));
}});

input.addEventListener('keydown', e => {{
  if (e.key === 'Enter' && !e.shiftKey) {{
    e.preventDefault();
    sendMessage();
  }}
}});

input.addEventListener('input', () => {{
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 180) + 'px';
}});

stopBtn.addEventListener('click', () => {{
  if (controller) controller.abort();
}});
}})();
</script>
</body>
</html>"""


def create_app(engine: InferenceEngine, model_name: str = "transformer-impl") -> FastAPI:
    app = FastAPI(title="Transformer Implementation Serving API", version="0.4.0")

    @app.get("/", response_class=HTMLResponse)
    def web_ui() -> HTMLResponse:
        return HTMLResponse(content=_build_chat_ui_html(model_name))

    @app.get("/favicon.ico")
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": model_name,
            "active_requests": len(engine.active),
            "waiting_requests": len(engine.waiting),
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "transformer-impl",
                }
            ],
        }

    @app.post("/v1/completions")
    def completions(req: CompletionRequest):
        req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        eos_id = getattr(engine.tokenizer, "eos_token_id", None) if engine.tokenizer else None

        if req.stream:
            def _event_stream():
                for _tok_id, piece, done in engine.stream_request(
                    prompt=req.prompt,
                    max_new_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_k=req.top_k,
                    top_p=req.top_p,
                    repetition_penalty=req.repetition_penalty,
                    eos_token_id=eos_id,
                    num_loops=req.num_loops,
                    enable_calculator=req.enable_calculator,
                ):
                    payload = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "text": piece,
                                "index": 0,
                                "finish_reason": "stop" if done else None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                _event_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        finished = engine.generate_batch(
            [req.prompt],
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            eos_token_id=eos_id,
            num_loops=req.num_loops,
            enable_calculator=req.enable_calculator,
        )[0]
        text = _decode_clean(engine.tokenizer, finished.generated_ids)
        return {
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "text": text,
                    "index": 0,
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(finished.prompt_ids),
                "completion_tokens": len(finished.generated_ids),
                "total_tokens": len(finished.prompt_ids) + len(finished.generated_ids),
            },
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest):
        from transformer_impl.agents.protocol import parse_tool_calls, strip_tool_blocks
        from transformer_impl.agents.tools import get_tool_pack

        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        active_registry = get_tool_pack(req.tool_pack) if req.enable_tools else None
        prompt_tools = req.tools if req.tools else (active_registry.to_openai_tools() if active_registry else None)
        prompt = _format_chat_prompt(req.messages, tools=prompt_tools, tool_choice=req.tool_choice)
        eos_id = getattr(engine.tokenizer, "eos_token_id", None) if engine.tokenizer else None

        if req.stream:
            def _event_stream():
                for _tok_id, piece, done in engine.stream_request(
                    prompt=prompt,
                    max_new_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_k=req.top_k,
                    top_p=req.top_p,
                    repetition_penalty=req.repetition_penalty,
                    eos_token_id=eos_id,
                    num_loops=req.num_loops,
                    enable_calculator=req.enable_calculator,
                    enable_tools=req.enable_tools,
                    tool_registry=active_registry,
                    max_tool_calls=req.max_tool_calls,
                ):
                    payload = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": piece},
                                "finish_reason": "stop" if done else None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                _event_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        finished = engine.generate_batch(
            [prompt],
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            eos_token_id=eos_id,
            num_loops=req.num_loops,
            enable_calculator=req.enable_calculator,
            enable_tools=req.enable_tools,
            tool_registry=active_registry,
            max_tool_calls=req.max_tool_calls,
        )[0]
        text = _decode_clean(engine.tokenizer, finished.generated_ids)

        if req.tools and not req.enable_tools:
            parsed_calls = parse_tool_calls(text)
            if parsed_calls:
                openai_calls = [
                    {
                        "id": f"call_{uuid.uuid4().hex[:10]}",
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                        },
                    }
                    for tc in parsed_calls
                ]
                return {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": strip_tool_blocks(text) or None,
                                "tool_calls": openai_calls,
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": len(finished.prompt_ids),
                        "completion_tokens": len(finished.generated_ids),
                        "total_tokens": len(finished.prompt_ids) + len(finished.generated_ids),
                    },
                }

        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(finished.prompt_ids),
                "completion_tokens": len(finished.generated_ids),
                "total_tokens": len(finished.prompt_ids) + len(finished.generated_ids),
            },
        }

    return app


def run_server(engine: InferenceEngine, host: str = "0.0.0.0", port: int = 8000, model_name: str = "transformer-impl"):
    import uvicorn
    app = create_app(engine, model_name=model_name)
    uvicorn.run(app, host=host, port=port)
