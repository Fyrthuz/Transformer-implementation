"""Unified Chatbot + Verifiable Reasoning Dataset (`chatbot_reasoning`).

Combines three complementary sources in a unified chat format:
  User: {prompt}
  Assistant:
  <think>
  {reasoning}
  </think>
  {answer}<eos>

Sources:
  1. `yahma/alpaca-cleaned` — real instruction / conversational chat turns (mix of
     thinking-framed and direct helpful responses so the model learns hybrid chat+CoT).
  2. `openai/gsm8k` (`main`, train) — real math word problems with CoT and exact answer_num.
  3. `reasoning_synth` generators — multi-step arithmetic, linear equations, word problems,
     sequences, and modular arithmetic with exact answer_num.
"""
import os
import re
import random
from . import register_dataset
from .base import BaseDatasetPreparer, DatasetOutput
from .tokenizer import train_bpe_tokenizer
from .reasoning_synth import _GENERATORS


_CHAT_THINK_TEMPLATES = [
    "Understand the user's request and organize a clear, helpful response.",
    "Break down the question carefully and answer concisely and accurately.",
    "Identify the key details asked by the user and compose a direct answer.",
]


@register_dataset("chatbot_reasoning")
class ChatbotReasoningPreparer(BaseDatasetPreparer):
    def prepare(self, cfg):
        seed = int(cfg.get("seed", 42))
        rng = random.Random(seed)
        max_train = int(cfg.get("max_train_chunks", 12000))
        max_test = int(cfg.get("max_test_chunks", 240))
        max_seq_len = int(cfg.get("max_seq_len", 320))
        vocab_size = int(cfg.get("vocab_size", 16000))
        cache_dir = cfg.get("cache_dir", "./data")
        offline_only = bool(cfg.get("offline_only", False))

        # Target proportions: ~45% Alpaca chat, ~30% GSM8K math, ~25% multi-step synth
        n_total = max_train + max_test
        n_alpaca = int(n_total * 0.45)
        n_gsm8k = int(n_total * 0.30)
        n_synth = max(1, n_total - n_alpaca - n_gsm8k)

        chat_triples: list[tuple[str, str, str]] = []
        math_triples: list[tuple[str, str, str]] = []

        if not offline_only:
            # 1. Real conversational / instruction data (Alpaca Cleaned)
            try:
                from datasets import load_dataset
                alpaca = load_dataset("yahma/alpaca-cleaned", split="train")
                indices = list(range(len(alpaca)))
                rng.shuffle(indices)
                for idx in indices:
                    if len(chat_triples) >= n_alpaca:
                        break
                    item = alpaca[idx]
                    instr = (item.get("instruction") or "").strip()
                    inp = (item.get("input") or "").strip()
                    out = (item.get("output") or "").strip()
                    if not instr or not out or len(instr) + len(inp) + len(out) > 1000:
                        continue
                    user_msg = f"{instr}\n{inp}" if inp else instr
                    prompt = f"User: {user_msg}\nAssistant:\n"
                    if rng.random() < 0.5:
                        thought = rng.choice(_CHAT_THINK_TEMPLATES)
                        resp = f"<think>\n{thought}\n</think>\n{out}"
                    else:
                        resp = out
                    chat_triples.append((prompt, resp, ""))
            except Exception as e:
                print(f"  [chatbot_reasoning] Warning: could not load alpaca-cleaned ({e}); continuing.")

            # 2. Real math CoT reasoning data (GSM8K)
            try:
                from datasets import load_dataset
                gsm = load_dataset("openai/gsm8k", "main", split="train")
                indices = list(range(len(gsm)))
                rng.shuffle(indices)
                for idx in indices:
                    if len(math_triples) >= n_gsm8k:
                        break
                    item = gsm[idx]
                    q = (item.get("question") or "").strip()
                    a = (item.get("answer") or "").strip()
                    if not q or not a or len(q) + len(a) > 1000:
                        continue
                    m = re.search(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", a)
                    if not m:
                        continue
                    ans_num = m.group(1).replace(",", "")
                    cot = a.split("####")[0].strip()
                    prompt = f"User: {q}\nAssistant:\n"
                    resp = f"<think>\n{cot}\n</think>\n\\boxed{{{ans_num}}}"
                    math_triples.append((prompt, resp, ans_num))
            except Exception as e:
                print(f"  [chatbot_reasoning] Warning: could not load gsm8k ({e}); continuing.")

        # 3. Deterministic multi-step verifiable reasoning (fills any shortfall cleanly)
        need_synth = max(n_synth, n_total - len(chat_triples) - len(math_triples))
        seen = {q for q, _, _ in math_triples}
        attempts = 0
        while len(math_triples) < (n_total - len(chat_triples)) and attempts < need_synth * 10:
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

        # Balanced test split: half chat, half verifiable reasoning
        n_test_chat = min(len(chat_triples) // 10, max_test // 2) if chat_triples else 0
        n_test_math = min(len(math_triples) // 10, max_test - n_test_chat)
        raw_test = chat_triples[:n_test_chat] + math_triples[:n_test_math]
        raw_train = chat_triples[n_test_chat:] + math_triples[n_test_math:]
        rng.shuffle(raw_train)
        rng.shuffle(raw_test)

        tok_path = os.path.join(cache_dir, f"chatbot_reasoning_v{vocab_size}_bpe.json")
        texts = [p + r for p, r, _ in raw_train[:min(10000, len(raw_train))]]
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
                padded = tokens + [pad_id] * (max_seq_len - len(tokens))
                labels = [-100] * len(p_ids) + r_ids + [-100] * (max_seq_len - len(tokens))
                out.append({
                    "input_ids": padded,
                    "labels": labels,
                    "attention_mask": [1] * len(tokens) + [0] * (max_seq_len - len(tokens)),
                    "prompt_ids": p_ids,
                    "text": padded,
                    "question": prompt,
                    "answer": resp,
                    "answer_num": ans_num,
                })
            return out

        def _encode_packed(items):
            """Pack multiple prompt+response sequences densely into max_seq_len chunks (~97% density)."""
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
            f"  [chatbot_reasoning] prepared train={len(train_data)} ({'packed' if use_packing else 'unpacked'}, "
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
