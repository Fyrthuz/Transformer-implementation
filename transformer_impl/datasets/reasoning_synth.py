"""Deterministic, zero-download Multi-Step Verifiable Reasoning Dataset.

Generates diverse problems with step-by-step <think>...</think> traces and
verifiable \\boxed{answer} outputs covering:
  1. Multi-step arithmetic chains: (a + b) * c - d
  2. Linear equations: a*x + b = c
  3. Multi-step word problems
  4. Sequence / pattern completion
  5. Modular / remainder arithmetic

Each item provides BOTH SFT keys (input_ids, labels masked on prompt, attention_mask)
AND GRPO keys (prompt_ids, question, answer, answer_num) for seamless 2-stage
Cold-Start SFT -> GRPO-R1 training pipelines.
"""
import os
import random
from . import register_dataset
from .base import BaseDatasetPreparer, DatasetOutput
from .tokenizer import train_bpe_tokenizer


def _gen_arith_chain(rng: random.Random) -> tuple[str, str, str]:
    a = rng.randint(2, 25)
    b = rng.randint(2, 25)
    c = rng.randint(2, 9)
    d = rng.randint(1, 20)
    op = rng.choice(["+", "-"])
    if op == "+":
        step1 = a + b
        s1_txt = f"{a} + {b} = {step1}"
    else:
        if a < b:
            a, b = b, a
        step1 = a - b
        s1_txt = f"{a} - {b} = {step1}"
    step2 = step1 * c
    op2 = rng.choice(["+", "-"])
    if op2 == "+":
        ans = step2 + d
        s3_txt = f"{step2} + {d} = {ans}"
    else:
        ans = step2 - d
        s3_txt = f"{step2} - {d} = {ans}"
    q = f"Question: Compute ({a} {op} {b}) * {c} {op2} {d}\nAnswer:\n"
    think = f"<think>\nStep 1: {s1_txt}.\nStep 2: {step1} * {c} = {step2}.\nStep 3: {s3_txt}.\n</think>\n\\boxed{{{ans}}}"
    return q, think, str(ans)


def _gen_linear_eq(rng: random.Random) -> tuple[str, str, str]:
    x = rng.randint(1, 25)
    a = rng.randint(2, 12)
    b = rng.randint(1, 30)
    sign = rng.choice(["+", "-"])
    if sign == "+":
        c = a * x + b
        step1_val = c - b
        s1 = f"Subtract {b} from both sides: {a}*x = {c} - {b} = {step1_val}."
    else:
        c = a * x - b
        step1_val = c + b
        s1 = f"Add {b} to both sides: {a}*x = {c} + {b} = {step1_val}."
    q = f"Question: Solve for x: {a}*x {sign} {b} = {c}\nAnswer:\n"
    think = f"<think>\nStep 1: {s1}\nStep 2: Divide by {a}: x = {step1_val} / {a} = {x}.\n</think>\n\\boxed{{{x}}}"
    return q, think, str(x)


def _gen_word_problem(rng: random.Random) -> tuple[str, str, str]:
    name = rng.choice(["Ana", "Leo", "Mia", "Sam", "Nora", "Kai"])
    item = rng.choice(["books", "apples", "pens", "cards", "boxes"])
    boxes = rng.randint(2, 9)
    per_box = rng.randint(3, 15)
    given = rng.randint(1, min(10, boxes * per_box - 1))
    bought = rng.randint(1, 12)
    total1 = boxes * per_box
    total2 = total1 + bought
    ans = total2 - given
    q = (
        f"Question: {name} has {boxes} bags with {per_box} {item} each. "
        f"{name} buys {bought} more and gives away {given}. How many {item} are left?\nAnswer:\n"
    )
    think = (
        f"<think>\n"
        f"Step 1: {boxes} * {per_box} = {total1}.\n"
        f"Step 2: {total1} + {bought} = {total2}.\n"
        f"Step 3: {total2} - {given} = {ans}.\n"
        f"</think>\n\\boxed{{{ans}}}"
    )
    return q, think, str(ans)


def _gen_sequence(rng: random.Random) -> tuple[str, str, str]:
    start = rng.randint(1, 20)
    kind = rng.choice(["arith", "step_grow"])
    if kind == "arith":
        diff = rng.randint(2, 11)
        seq = [start + i * diff for i in range(4)]
        ans = start + 4 * diff
        think = (
            f"<think>\n"
            f"Step 1: {seq[1]} - {seq[0]} = {diff}, {seq[2]} - {seq[1]} = {diff}.\n"
            f"Step 2: Next = {seq[3]} + {diff} = {ans}.\n"
            f"</think>\n\\boxed{{{ans}}}"
        )
    else:
        d0 = rng.randint(1, 5)
        seq = [start, start + d0, start + d0 + (d0 + 2), start + d0 + (d0 + 2) + (d0 + 4)]
        next_d = d0 + 6
        ans = seq[-1] + next_d
        think = (
            f"<think>\n"
            f"Step 1: Diffs are {d0}, {d0+2}, {d0+4}.\n"
            f"Step 2: Next diff is {next_d}, so {seq[-1]} + {next_d} = {ans}.\n"
            f"</think>\n\\boxed{{{ans}}}"
        )
    seq_str = ", ".join(str(v) for v in seq)
    q = f"Question: Find the next number in the sequence: {seq_str}, ?\nAnswer:\n"
    return q, think, str(ans)


def _gen_modular(rng: random.Random) -> tuple[str, str, str]:
    a = rng.randint(3, 19)
    b = rng.randint(2, 12)
    c = rng.randint(1, 15)
    m = rng.randint(3, 9)
    prod = a * b
    total = prod + c
    ans = total % m
    q = f"Question: What is the remainder when ({a} * {b} + {c}) is divided by {m}?\nAnswer:\n"
    think = (
        f"<think>\n"
        f"Step 1: {a} * {b} = {prod}.\n"
        f"Step 2: {prod} + {c} = {total}.\n"
        f"Step 3: {total} mod {m} = {ans}.\n"
        f"</think>\n\\boxed{{{ans}}}"
    )
    return q, think, str(ans)


_GENERATORS = [_gen_arith_chain, _gen_linear_eq, _gen_word_problem, _gen_sequence, _gen_modular]


@register_dataset("reasoning_synth")
class ReasoningSynthPreparer(BaseDatasetPreparer):
    """Zero-download multi-step reasoning dataset supporting SFT cold-start AND GRPO-R1."""

    def prepare(self, cfg):
        seed = int(cfg.get("seed", 42))
        rng = random.Random(seed)
        max_train = int(cfg.get("max_train_chunks", 4000))
        max_test = int(cfg.get("max_test_chunks", 250))
        max_seq_len = int(cfg.get("max_seq_len", 160))
        vocab_size = int(cfg.get("vocab_size", 512))
        cache_dir = cfg.get("cache_dir", "./data")

        # Deduplicate questions so train and test sets are strictly disjoint
        seen = set()
        all_items = []
        target = max_train + max_test
        attempts = 0
        while len(all_items) < target and attempts < target * 10:
            attempts += 1
            gen_fn = _GENERATORS[len(all_items) % len(_GENERATORS)]
            q, think, ans = gen_fn(rng)
            if q in seen:
                continue
            seen.add(q)
            all_items.append((q, think, ans))

        rng.shuffle(all_items)
        raw_test = all_items[:max_test]
        raw_train = all_items[max_test:max_test + max_train]

        tok_path = os.path.join(cache_dir, f"reasoning_synth_v{vocab_size}_bpe.json")
        texts = [q + t for q, t, _ in raw_train[:min(4000, len(raw_train))]]
        tokenizer = train_bpe_tokenizer(texts, vocab_size=vocab_size, cache_path=tok_path)

        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id

        def _encode_list(items):
            out = []
            for q, think, ans in items:
                p_ids = tokenizer.encode(q)
                r_ids = tokenizer.encode(think)
                if eos_id is not None:
                    r_ids = r_ids + [eos_id]
                tokens = p_ids + r_ids
                if len(tokens) > max_seq_len:
                    continue
                padded = tokens + [pad_id] * (max_seq_len - len(tokens))
                labels = [-100] * len(p_ids) + r_ids + [-100] * (max_seq_len - len(tokens))
                out.append({
                    "input_ids": padded,
                    "labels": labels,
                    "attention_mask": [1] * len(tokens) + [0] * (max_seq_len - len(tokens)),
                    "prompt_ids": p_ids,
                    "text": padded,
                    "question": q,
                    "answer": think,
                    "answer_num": ans,
                })
            return out

        train_data = _encode_list(raw_train)
        test_data = _encode_list(raw_test)

        return DatasetOutput(
            train_data=train_data,
            test_data=test_data,
            vocab_size=tokenizer.vocab_size,
            pad_token_id=pad_id,
            tokenizer=tokenizer,
        )
