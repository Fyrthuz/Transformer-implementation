"""Diverse Multi-Domain Pre-training & Multi-Turn Chatbot+Reasoning Datasets.

Registers two complementary datasets sharing the EXACT same cached BPE tokenizer
(`chatgpt_diverse_v{vocab_size}_bpe.json`) so embeddings align 1-to-1 across
Pre-training -> SFT -> GRPO-R1 -> Live Serving:

1. `pretrain_diverse`:
   - 45% `HuggingFaceTB/cosmopedia-100k` (textbooks, explanations, educational prose)
   - 35% `Salesforce/wikitext` (`wikitext-103-raw-v1`, encyclopedic articles)
   - 20% `roneneldan/TinyStories` (clean, fluent English narratives)
   Packed densely into non-overlapping `max_seq_len` chunks (100% token density).

2. `chatbot_diverse`:
   - 30% `HuggingFaceH4/ultrachat_200k` (real multi-turn ChatGPT conversations)
   - 25% `yahma/alpaca-cleaned` (general instructions, coding, brainstorming)
   - 15% `databricks/databricks-dolly-15k` (human-written QA, summary, creative)
   - 15% `openai/gsm8k` (real math CoT with `<think>...</think>\\boxed{ans}`)
   - 15% `reasoning_synth` (deterministic multi-step verifiable reasoning)
   Supports `packing=True` (dense SFT) and `packing=False` (GRPO / eval).
"""
import os
import re
import random
import torch

from . import register_dataset
from .base import BaseDatasetPreparer, DatasetOutput
from .tokenizer import train_bpe_tokenizer
from .reasoning_synth import _GENERATORS


_CHAT_THINK_TEMPLATES = [
    "Understand the user's request and organize a clear, helpful response.",
    "Break down the question carefully and answer concisely and accurately.",
    "Identify the key details asked by the user and compose a direct answer.",
    "Think through the core concept step by step, then explain it clearly.",
]

_TOKENIZER_SEED_PHRASES = [
    "User: Explain what gravity is in simple terms.\nAssistant:\n",
    "<think>\nLet's reason through this step by step.\n</think>\n",
    "The answer is \\boxed{42}.",
    "User: Write a short story about a curious robot.\nAssistant:\n",
    "User: Summarize the main idea clearly.\nAssistant:\n",
    "System: You are a helpful, concise, and thoughtful AI assistant.\n",
]

_OFFLINE_PROSE_TOPICS = [
    (
        "Gravity",
        "Gravity is a fundamental force that pulls objects with mass toward one another. "
        "On Earth, gravity keeps our feet on the ground and pulls the Moon into orbit around our planet. "
        "Albert Einstein described gravity as the curvature of spacetime caused by mass and energy.",
    ),
    (
        "Photosynthesis",
        "Plants convert sunlight, water, and carbon dioxide into glucose and oxygen through photosynthesis. "
        "Inside leaf cells, chlorophyll absorbs light energy and drives chemical reactions that store energy in sugar molecules. "
        "This process sustains food webs and releases the oxygen that animals breathe.",
    ),
    (
        "Algorithms",
        "An algorithm is a finite sequence of clear instructions used to solve a problem or perform a computation. "
        "Engineers analyze algorithms by measuring how their runtime and memory grow as the input becomes larger. "
        "Sorting, searching, and shortest-path routines are classic building blocks of modern software.",
    ),
    (
        "Neural Networks",
        "A neural network learns patterns from data by adjusting weights connecting layers of simple mathematical units. "
        "During training, backpropagation computes gradients that tell each parameter how to reduce prediction error. "
        "Transformers use self-attention so every token can weigh information from all earlier tokens in the sequence.",
    ),
    (
        "Ocean Currents",
        "Ocean currents move vast amounts of warm and cold water around the globe. "
        "Surface currents are driven mostly by wind and the rotation of the Earth, while deep currents depend on temperature and salinity. "
        "Together, these flows regulate regional climates and distribute nutrients to marine ecosystems.",
    ),
    (
        "The Little Lantern",
        "Once upon a time, a curious little fox found a glowing brass lantern near the edge of the quiet forest. "
        "She carried it along the winding path to help a sleepy owl find his favorite tall oak tree. "
        "By morning, the forest friends shared warm berries and thanked the fox for her kindness.",
    ),
]


def _shared_tokenizer_path(cache_dir: str, vocab_size: int) -> str:
    return os.path.join(cache_dir, f"chatgpt_diverse_v{vocab_size}_bpe.json")


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _stream_cosmopedia(target_chars: int, rng: random.Random) -> list[str]:
    from datasets import load_dataset
    docs: list[str] = []
    total = 0
    ds = load_dataset("HuggingFaceTB/cosmopedia-100k", split="train", streaming=True)
    for row in ds:
        txt = _clean_text(row.get("text") or "")
        if len(txt) < 120:
            continue
        # Cap individual docs so many diverse topics fit in the budget
        if len(txt) > 6000:
            txt = txt[:6000]
        docs.append(txt)
        total += len(txt)
        if total >= target_chars:
            break
    rng.shuffle(docs)
    return docs


def _stream_wikitext103(target_chars: int, rng: random.Random) -> list[str]:
    from datasets import load_dataset
    docs: list[str] = []
    total = 0
    buf: list[str] = []
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    for row in ds:
        line = (row.get("text") or "").strip()
        if not line:
            if buf:
                para = _clean_text("\n".join(buf))
                buf = []
                if len(para) >= 120:
                    if len(para) > 6000:
                        para = para[:6000]
                    docs.append(para)
                    total += len(para)
                    if total >= target_chars:
                        break
            continue
        # Skip bare section headings that just contain "= Title ="
        if line.startswith("= ") and line.endswith(" ="):
            if buf:
                para = _clean_text("\n".join(buf))
                buf = []
                if len(para) >= 120:
                    docs.append(para[:6000])
                    total += min(len(para), 6000)
                    if total >= target_chars:
                        break
            continue
        buf.append(line)
    if buf and total < target_chars:
        para = _clean_text("\n".join(buf))
        if len(para) >= 120:
            docs.append(para[:6000])
    rng.shuffle(docs)
    return docs


def _stream_tinystories(target_chars: int, rng: random.Random) -> list[str]:
    from datasets import load_dataset
    docs: list[str] = []
    total = 0
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    for row in ds:
        txt = _clean_text(row.get("text") or "")
        if len(txt) < 80:
            continue
        if len(txt) > 3000:
            txt = txt[:3000]
        docs.append(txt)
        total += len(txt)
        if total >= target_chars:
            break
    rng.shuffle(docs)
    return docs


def _build_offline_docs(target_chars: int, rng: random.Random) -> list[str]:
    docs: list[str] = []
    total = 0
    i = 0
    while total < target_chars:
        title, body = _OFFLINE_PROSE_TOPICS[i % len(_OFFLINE_PROSE_TOPICS)]
        doc = f"{title}\n\n{body} In summary, understanding {title.lower()} helps us reason about the world clearly."
        docs.append(doc)
        total += len(doc)
        i += 1
    rng.shuffle(docs)
    return docs


@register_dataset("pretrain_diverse")
class PretrainDiversePreparer(BaseDatasetPreparer):
    def prepare(self, cfg):
        seed = int(cfg.get("seed", 42))
        rng = random.Random(seed)
        max_train = int(cfg.get("max_train_chunks", 60000))
        max_test = int(cfg.get("max_test_chunks", 400))
        max_seq_len = int(cfg.get("max_seq_len", 384))
        vocab_size = int(cfg.get("vocab_size", 16000))
        cache_dir = cfg.get("cache_dir", "./data")
        offline_only = bool(cfg.get("offline_only", False))

        os.makedirs(cache_dir, exist_ok=True)
        tok_path = _shared_tokenizer_path(cache_dir, vocab_size)
        chunk_cache = os.path.join(
            cache_dir,
            f"pretrain_diverse_v{vocab_size}_s{max_seq_len}_n{max_train}_t{max_test}.pt",
        )

        # Fast path: reuse cached encoded chunks AND shared tokenizer
        if not offline_only and os.path.exists(chunk_cache) and os.path.exists(tok_path):
            from .tokenizer import BPETokenizer
            tokenizer = BPETokenizer(path=tok_path)
            saved = torch.load(chunk_cache, weights_only=True)
            train_chunks = saved["train"].tolist()
            test_chunks = saved["test"].tolist()
            print(
                f"  [pretrain_diverse] loaded cache: train={len(train_chunks)} "
                f"test={len(test_chunks)} seq={max_seq_len} vocab={tokenizer.vocab_size}"
            )
            return DatasetOutput(
                train_data=[{"input_ids": c} for c in train_chunks],
                test_data=[{"input_ids": c} for c in test_chunks],
                vocab_size=tokenizer.vocab_size,
                pad_token_id=tokenizer.pad_token_id,
                tokenizer=tokenizer,
            )

        target_tokens = (max_train + max_test) * max_seq_len
        # ~4.3 chars/token typical for English BPE, plus 15% safety margin
        target_chars = int(target_tokens * 4.6)

        if offline_only:
            docs_cosmo = _build_offline_docs(int(target_chars * 0.45), rng)
            docs_wiki = _build_offline_docs(int(target_chars * 0.35), rng)
            docs_tiny = _build_offline_docs(int(target_chars * 0.20), rng)
        else:
            print(f"  [pretrain_diverse] streaming ~{target_chars/1e6:.1f}M chars across 3 domains...")
            try:
                docs_cosmo = _stream_cosmopedia(int(target_chars * 0.45), rng)
                print(f"    cosmopedia-100k: {len(docs_cosmo)} docs")
            except Exception as e:
                print(f"  [pretrain_diverse] Warning: cosmopedia-100k failed ({e})")
                docs_cosmo = []

            try:
                docs_wiki = _stream_wikitext103(int(target_chars * 0.35), rng)
                print(f"    wikitext-103-raw-v1: {len(docs_wiki)} docs")
            except Exception as e:
                print(f"  [pretrain_diverse] Warning: wikitext-103 failed ({e})")
                docs_wiki = []

            try:
                docs_tiny = _stream_tinystories(int(target_chars * 0.20), rng)
                print(f"    TinyStories: {len(docs_tiny)} docs")
            except Exception as e:
                print(f"  [pretrain_diverse] Warning: TinyStories failed ({e})")
                docs_tiny = []

            if not (docs_cosmo or docs_wiki or docs_tiny):
                raise RuntimeError("pretrain_diverse failed to stream any domain from HuggingFace Hub.")

        # Balanced tokenizer training sample across all domains + chat/reasoning markers
        if not os.path.exists(tok_path):
            sample_docs = (
                docs_cosmo[:4000]
                + docs_wiki[:4000]
                + docs_tiny[:4000]
                + (_TOKENIZER_SEED_PHRASES * 20)
            )
            rng.shuffle(sample_docs)
            print(f"  [pretrain_diverse] training shared BPE tokenizer (v={vocab_size}) -> {tok_path}")
            tokenizer = train_bpe_tokenizer(sample_docs, vocab_size=vocab_size, cache_path=tok_path)
        else:
            from .tokenizer import BPETokenizer
            tokenizer = BPETokenizer(path=tok_path)

        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
        all_docs = docs_cosmo + docs_wiki + docs_tiny
        rng.shuffle(all_docs)

        # Concatenate densely with EOS separator and slice into exact max_seq_len chunks
        needed_tokens = (max_train + max_test) * max_seq_len
        token_stream: list[int] = []
        batch_size = 512
        for i in range(0, len(all_docs), batch_size):
            batch_texts = all_docs[i : i + batch_size]
            if hasattr(tokenizer, "tokenizer") and hasattr(tokenizer.tokenizer, "encode_batch"):
                encs = tokenizer.tokenizer.encode_batch(batch_texts)
                for enc in encs:
                    if enc.ids:
                        token_stream.extend(enc.ids)
                        token_stream.append(eos_id)
            else:
                for t in batch_texts:
                    ids = tokenizer.encode(t)
                    if ids:
                        token_stream.extend(ids)
                        token_stream.append(eos_id)
            if len(token_stream) >= needed_tokens:
                break

        n_chunks = len(token_stream) // max_seq_len
        all_chunks = [
            token_stream[i * max_seq_len : (i + 1) * max_seq_len]
            for i in range(n_chunks)
        ]
        if n_chunks <= max_test:
            split = max(1, int(n_chunks * 0.85))
            train_chunks = all_chunks[:split]
            test_chunks = all_chunks[split:]
        else:
            test_chunks = all_chunks[-max_test:]
            train_chunks = all_chunks[:-max_test][:max_train]

        if not offline_only and train_chunks and test_chunks:
            torch.save(
                {
                    "train": torch.tensor(train_chunks, dtype=torch.int32),
                    "test": torch.tensor(test_chunks, dtype=torch.int32),
                },
                chunk_cache,
            )

        print(
            f"  [pretrain_diverse] prepared train={len(train_chunks)} "
            f"({len(train_chunks)*max_seq_len/1e6:.2f}M tok, 100% dense) "
            f"test={len(test_chunks)} vocab={tokenizer.vocab_size} "
            f"(cosmo={len(docs_cosmo)}, wiki={len(docs_wiki)}, tiny={len(docs_tiny)})"
        )
        return DatasetOutput(
            train_data=[{"input_ids": c} for c in train_chunks],
            test_data=[{"input_ids": c} for c in test_chunks],
            vocab_size=tokenizer.vocab_size,
            pad_token_id=tokenizer.pad_token_id,
            tokenizer=tokenizer,
        )


def _format_ultrachat_item(row: dict, rng: random.Random) -> tuple[str, str, str] | None:
    msgs = row.get("messages") or []
    cleaned = []
    for m in msgs:
        role = (m.get("role") or "").strip().lower()
        content = (m.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            cleaned.append((role, content))
    if len(cleaned) < 2 or cleaned[0][0] != "user":
        return None
    # Keep 1-turn or 2-turn conversations so they fit comfortably in 384 tokens
    max_pairs = 2 if (len(cleaned) >= 4 and rng.random() < 0.45) else 1
    selected = []
    for r, c in cleaned:
        selected.append((r, c))
        if len(selected) >= max_pairs * 2:
            break
    if selected[-1][0] != "assistant":
        selected.pop()
    if len(selected) < 2 or selected[-1][0] != "assistant":
        return None

    prompt_parts = []
    for role, content in selected[:-1]:
        label = "User" if role == "user" else "Assistant"
        if role == "user":
            prompt_parts.append(f"{label}: {content}")
        else:
            prompt_parts.append(f"{label}:\n{content}")
    prompt = "\n".join(prompt_parts) + "\nAssistant:\n"
    resp = selected[-1][1]
    if len(prompt) + len(resp) > 1200:
        return None
    if rng.random() < 0.25:
        resp = f"<think>\n{rng.choice(_CHAT_THINK_TEMPLATES)}\n</think>\n{resp}"
    return (prompt, resp, "")


@register_dataset("chatbot_diverse")
class ChatbotDiversePreparer(BaseDatasetPreparer):
    def prepare(self, cfg):
        seed = int(cfg.get("seed", 42))
        rng = random.Random(seed)
        max_train = int(cfg.get("max_train_chunks", 24000))
        max_test = int(cfg.get("max_test_chunks", 300))
        max_seq_len = int(cfg.get("max_seq_len", 384))
        vocab_size = int(cfg.get("vocab_size", 16000))
        cache_dir = cfg.get("cache_dir", "./data")
        offline_only = bool(cfg.get("offline_only", False))

        os.makedirs(cache_dir, exist_ok=True)
        n_total = max_train + max_test
        raw_cache = os.path.join(cache_dir, f"chatbot_diverse_raw_n{n_total}_s{seed}.pt")

        chat_triples: list[tuple[str, str, str]] = []
        math_triples: list[tuple[str, str, str]] = []

        if not offline_only and os.path.exists(raw_cache):
            cached = torch.load(raw_cache, weights_only=False)
            chat_triples = cached["chat_triples"]
            math_triples = cached["math_triples"]
            print(
                f"  [chatbot_diverse] loaded raw cache: chat={len(chat_triples)} math={len(math_triples)}"
            )
        else:
            # Target proportions: 30% UltraChat, 25% Alpaca, 15% Dolly, 15% GSM8K, 15% Synth Reasoning
            n_ultrachat = int(n_total * 0.30)
            n_alpaca = int(n_total * 0.25)
            n_dolly = int(n_total * 0.15)
            n_gsm8k = int(n_total * 0.15)
            n_synth = max(1, n_total - n_ultrachat - n_alpaca - n_dolly - n_gsm8k)

            if not offline_only:
                # 1. UltraChat 200k (multi-turn conversations)
                try:
                    from datasets import load_dataset
                    uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
                    count = 0
                    for row in uc:
                        triple = _format_ultrachat_item(row, rng)
                        if triple is None:
                            continue
                        chat_triples.append(triple)
                        count += 1
                        if count >= n_ultrachat:
                            break
                    print(f"    ultrachat_200k: {count}")
                except Exception as e:
                    print(f"  [chatbot_diverse] Warning: ultrachat_200k failed ({e})")

                # 2. Alpaca Cleaned (general instructions)
                try:
                    from datasets import load_dataset
                    alpaca = load_dataset("yahma/alpaca-cleaned", split="train")
                    indices = list(range(len(alpaca)))
                    rng.shuffle(indices)
                    count = 0
                    for idx in indices:
                        if count >= n_alpaca:
                            break
                        item = alpaca[idx]
                        instr = (item.get("instruction") or "").strip()
                        inp = (item.get("input") or "").strip()
                        out = (item.get("output") or "").strip()
                        if not instr or not out or len(instr) + len(inp) + len(out) > 1100:
                            continue
                        user_msg = f"{instr}\n{inp}" if inp else instr
                        prompt = f"User: {user_msg}\nAssistant:\n"
                        if rng.random() < 0.30:
                            resp = f"<think>\n{rng.choice(_CHAT_THINK_TEMPLATES)}\n</think>\n{out}"
                        else:
                            resp = out
                        chat_triples.append((prompt, resp, ""))
                        count += 1
                    print(f"    alpaca-cleaned: {count}")
                except Exception as e:
                    print(f"  [chatbot_diverse] Warning: alpaca-cleaned failed ({e})")

                # 3. Databricks Dolly 15k (open QA, summary, creative writing)
                try:
                    from datasets import load_dataset
                    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
                    indices = list(range(len(dolly)))
                    rng.shuffle(indices)
                    count = 0
                    for idx in indices:
                        if count >= n_dolly:
                            break
                        item = dolly[idx]
                        instr = (item.get("instruction") or "").strip()
                        ctx = (item.get("context") or "").strip()
                        out = (item.get("response") or "").strip()
                        if not instr or not out or len(instr) + len(ctx) + len(out) > 1100:
                            continue
                        user_msg = f"{instr}\nContext: {ctx}" if ctx else instr
                        prompt = f"User: {user_msg}\nAssistant:\n"
                        if rng.random() < 0.30:
                            resp = f"<think>\n{rng.choice(_CHAT_THINK_TEMPLATES)}\n</think>\n{out}"
                        else:
                            resp = out
                        chat_triples.append((prompt, resp, ""))
                        count += 1
                    print(f"    dolly-15k: {count}")
                except Exception as e:
                    print(f"  [chatbot_diverse] Warning: dolly-15k failed ({e})")

                # 4. GSM8K (real math CoT with exact answer_num)
                try:
                    from datasets import load_dataset
                    gsm = load_dataset("openai/gsm8k", "main", split="train")
                    indices = list(range(len(gsm)))
                    rng.shuffle(indices)
                    count = 0
                    for idx in indices:
                        if count >= n_gsm8k:
                            break
                        item = gsm[idx]
                        q = (item.get("question") or "").strip()
                        a = (item.get("answer") or "").strip()
                        if not q or not a or len(q) + len(a) > 1100:
                            continue
                        m = re.search(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", a)
                        if not m:
                            continue
                        ans_num = m.group(1).replace(",", "")
                        cot = a.split("####")[0].strip()
                        prompt = f"User: {q}\nAssistant:\n"
                        resp = f"<think>\n{cot}\n</think>\n\\boxed{{{ans_num}}}"
                        math_triples.append((prompt, resp, ans_num))
                        count += 1
                    print(f"    gsm8k: {count}")
                except Exception as e:
                    print(f"  [chatbot_diverse] Warning: gsm8k failed ({e})")

            # 5. Deterministic multi-step verifiable reasoning (also fills shortfall / offline mode)
            target_math = max(len(math_triples) + n_synth, n_total - len(chat_triples))
            seen = {q for q, _, _ in math_triples}
            attempts = 0
            max_attempts = max(100, (target_math - len(math_triples)) * 12)
            while len(math_triples) < target_math and attempts < max_attempts:
                attempts += 1
                gen_fn = _GENERATORS[attempts % len(_GENERATORS)]
                q_raw, think_raw, ans_num = gen_fn(rng)
                user_q = q_raw.replace("Question: ", "").replace("\nAnswer:\n", "").strip()
                prompt = f"User: {user_q}\nAssistant:\n"
                if prompt in seen:
                    continue
                seen.add(prompt)
                math_triples.append((prompt, think_raw, ans_num))

            rng.shuffle(chat_triples)
            rng.shuffle(math_triples)

            if not offline_only:
                torch.save({"chat_triples": chat_triples, "math_triples": math_triples}, raw_cache)

        # Balanced test split: half chat, half verifiable reasoning
        n_test_chat = min(len(chat_triples) // 10, max_test // 2) if chat_triples else 0
        n_test_math = min(len(math_triples) // 10, max_test - n_test_chat)
        raw_test = chat_triples[:n_test_chat] + math_triples[:n_test_math]
        raw_train = chat_triples[n_test_chat:] + math_triples[n_test_math:]
        rng.shuffle(raw_train)
        rng.shuffle(raw_test)

        # ALWAYS reuse shared tokenizer from pretrain_diverse when present
        tok_path = _shared_tokenizer_path(cache_dir, vocab_size)
        if os.path.exists(tok_path):
            from .tokenizer import BPETokenizer
            tokenizer = BPETokenizer(path=tok_path)
        else:
            texts = [p + r for p, r, _ in raw_train[:min(10000, len(raw_train))]] + (_TOKENIZER_SEED_PHRASES * 10)
            tokenizer = train_bpe_tokenizer(texts, vocab_size=vocab_size, cache_path=tok_path)

        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id

        def _encode_unpacked(items):
            out = []
            for prompt, resp, ans_num in items:
                p_ids = tokenizer.encode(prompt)
                r_ids = tokenizer.encode(resp)
                if eos_id is not None:
                    r_ids = r_ids + [eos_id]
                tokens = p_ids + r_ids
                if len(tokens) > max_seq_len or not p_ids or not r_ids:
                    continue
                pad_n = max_seq_len - len(tokens)
                padded = tokens + [pad_id] * pad_n
                labels = [-100] * len(p_ids) + r_ids + [-100] * pad_n
                out.append({
                    "input_ids": padded,
                    "labels": labels,
                    "attention_mask": [1] * len(tokens) + [0] * pad_n,
                    "prompt_ids": p_ids,
                    "text": padded,
                    "question": prompt,
                    "answer": resp,
                    "answer_num": ans_num,
                })
            return out

        def _encode_packed(items):
            packed_out = []
            buf_ids: list[int] = []
            buf_lbl: list[int] = []
            for prompt, resp, _ans in items:
                p_ids = tokenizer.encode(prompt)
                r_ids = tokenizer.encode(resp)
                if eos_id is not None:
                    r_ids = r_ids + [eos_id]
                tokens = p_ids + r_ids
                labels = [-100] * len(p_ids) + r_ids
                if not p_ids or not r_ids or len(tokens) > max_seq_len:
                    continue
                if len(buf_ids) + len(tokens) > max_seq_len:
                    if buf_ids:
                        pad_n = max_seq_len - len(buf_ids)
                        packed_out.append({
                            "input_ids": buf_ids + [pad_id] * pad_n,
                            "labels": buf_lbl + [-100] * pad_n,
                            "attention_mask": [1] * len(buf_ids) + [0] * pad_n,
                        })
                    buf_ids = list(tokens)
                    buf_lbl = list(labels)
                else:
                    buf_ids.extend(tokens)
                    buf_lbl.extend(labels)
            if buf_ids:
                pad_n = max_seq_len - len(buf_ids)
                packed_out.append({
                    "input_ids": buf_ids + [pad_id] * pad_n,
                    "labels": buf_lbl + [-100] * pad_n,
                    "attention_mask": [1] * len(buf_ids) + [0] * pad_n,
                })
            return packed_out

        use_packing = bool(cfg.get("packing", False))
        train_data = _encode_packed(raw_train) if use_packing else _encode_unpacked(raw_train)[:max_train]
        test_data = _encode_unpacked(raw_test)[:max_test]
        real_toks = sum(sum(x["attention_mask"]) for x in train_data)
        total_toks = max(1, len(train_data) * max_seq_len)
        print(
            f"  [chatbot_diverse] prepared train={len(train_data)} ({'packed' if use_packing else 'unpacked'}, "
            f"density={100.0*real_toks/total_toks:.1f}%) test={len(test_data)} "
            f"(chat={len(chat_triples)}, math={len(math_triples)}, vocab={tokenizer.vocab_size})"
        )
        return DatasetOutput(
            train_data=train_data,
            test_data=test_data,
            vocab_size=tokenizer.vocab_size,
            pad_token_id=pad_id,
            tokenizer=tokenizer,
        )
