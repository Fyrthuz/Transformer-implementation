"""Extended open-source dataset catalog: Pre-training, SFT/Chat, Reasoning/CoT, and Alignment."""
import os
import re
from . import register_dataset
from .base import BaseDatasetPreparer, DatasetOutput
from .hf_dataset import HuggingFaceDatasetPreparer
from transformer_impl.verifiers.math_verifier import extract_math_answer


# ---------------------------------------------------------------------------
# Pre-training datasets (7 new)
# ---------------------------------------------------------------------------

@register_dataset("openwebtext")
class OpenWebTextPreparer(HuggingFaceDatasetPreparer):
    HF_PATH = "Skylion007/openwebtext"
    TEXT_FIELD = "text"
    DEFAULT_STREAMING = True
    MAX_RAW_DOCS = 25000


@register_dataset("cosmopedia")
class CosmopediaPreparer(HuggingFaceDatasetPreparer):
    HF_PATH = "HuggingFaceTB/cosmopedia-100k"
    TEXT_FIELD = "text"
    MAX_RAW_DOCS = 50000


@register_dataset("smollm_corpus")
class SmolLMCorpusPreparer(HuggingFaceDatasetPreparer):
    HF_PATH = "HuggingFaceTB/smollm-corpus"
    HF_CONFIG = "cosmopedia-v2"
    TEXT_FIELD = "text"
    DEFAULT_STREAMING = True
    MAX_RAW_DOCS = 25000


@register_dataset("pg19")
class PG19Preparer(HuggingFaceDatasetPreparer):
    HF_PATH = "deepmind/pg19"
    TEXT_FIELD = "text"
    DEFAULT_STREAMING = True
    MAX_RAW_DOCS = 200


@register_dataset("c4_en")
class C4EnglishPreparer(HuggingFaceDatasetPreparer):
    HF_PATH = "allenai/c4"
    HF_CONFIG = "en"
    TEXT_FIELD = "text"
    DEFAULT_STREAMING = True
    MAX_RAW_DOCS = 25000


@register_dataset("wikipedia")
class WikipediaPreparer(HuggingFaceDatasetPreparer):
    HF_PATH = "wikimedia/wikipedia"
    HF_CONFIG = "20231101.en"
    TEXT_FIELD = "text"
    DEFAULT_STREAMING = True
    MAX_RAW_DOCS = 25000


@register_dataset("the_stack_smol")
class TheStackSmolPreparer(HuggingFaceDatasetPreparer):
    HF_PATH = "bigcode/the-stack-smol"
    TEXT_FIELD = "content"
    DEFAULT_STREAMING = True
    MAX_RAW_DOCS = 15000


# ---------------------------------------------------------------------------
# Generic SFT / Reasoning / Preference base preparers
# ---------------------------------------------------------------------------

class _HFSFTPreparer(BaseDatasetPreparer):
    HF_PATH: str = ""
    HF_CONFIG: str | None = None
    HF_SPLIT: str = "train"
    DEFAULT_MAX_EXAMPLES: int = 30000

    def extract_pair(self, item: dict) -> tuple[str, str] | None:
        raise NotImplementedError

    def prepare(self, cfg):
        from datasets import load_dataset
        from transformer_impl.datasets.tokenizer import train_bpe_tokenizer

        kwargs = {"split": self.HF_SPLIT, "streaming": cfg.get("streaming", False)}
        ds = load_dataset(self.HF_PATH, self.HF_CONFIG, **kwargs) if self.HF_CONFIG else load_dataset(self.HF_PATH, **kwargs)

        max_items = cfg.get("max_train_chunks", self.DEFAULT_MAX_EXAMPLES)
        max_seq_len = cfg.get("max_seq_len", 512)
        pairs = []
        for idx, item in enumerate(ds):
            if max_items and idx >= max_items * 2:
                break
            pair = self.extract_pair(item)
            if pair and pair[0].strip() and pair[1].strip():
                pairs.append(pair)
            if max_items and len(pairs) >= max_items:
                break

        cache_dir = cfg.get("cache_dir", "./data")
        safe = self.HF_PATH.replace("/", "_")
        tok = train_bpe_tokenizer(
            [p + "\n" + r for p, r in pairs[:10000]],
            vocab_size=cfg.get("vocab_size", 8192),
            cache_path=os.path.join(cache_dir, f"{safe}_bpe.json"),
        )

        examples = []
        for prompt, response in pairs:
            p_ids = tok.encode(prompt)
            r_ids = tok.encode(response)
            if tok.eos_token_id is not None:
                r_ids = r_ids + [tok.eos_token_id]
            tokens = p_ids + r_ids
            if len(tokens) <= max_seq_len and len(p_ids) >= 1:
                padded = tokens + [tok.pad_token_id] * (max_seq_len - len(tokens))
                labels = [-100] * len(p_ids) + r_ids + [-100] * (max_seq_len - len(tokens))
                examples.append({
                    "input_ids": padded,
                    "labels": labels[:max_seq_len],
                    "attention_mask": [1] * len(tokens) + [0] * (max_seq_len - len(tokens)),
                    "prompt_ids": p_ids,
                })

        n_test = max(1, len(examples) // 10)
        return DatasetOutput(
            train_data=examples[n_test:] or examples,
            test_data=examples[:n_test],
            vocab_size=tok.vocab_size,
            pad_token_id=tok.pad_token_id,
            tokenizer=tok,
        )


def _format_messages_pair(messages: list[dict]) -> tuple[str, str] | None:
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    prompt_parts = []
    last_resp = None
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = (m.get("role") or m.get("from") or "user").lower()
        content = m.get("content") or m.get("value") or ""
        if role in ("assistant", "gpt"):
            last_resp = content
        else:
            prompt_parts.append(f"{role.capitalize()}: {content}")
    if not prompt_parts or not last_resp:
        return None
    return "\n".join(prompt_parts) + "\nAssistant:\n", last_resp


# ---------------------------------------------------------------------------
# SFT / Chat / Code datasets (4 new)
# ---------------------------------------------------------------------------

@register_dataset("ultrachat")
class UltraChatPreparer(_HFSFTPreparer):
    HF_PATH = "HuggingFaceH4/ultrachat_200k"
    HF_SPLIT = "train_sft"

    def extract_pair(self, item):
        return _format_messages_pair(item.get("messages", []))


@register_dataset("slimorca")
class SlimOrcaPreparer(_HFSFTPreparer):
    HF_PATH = "Open-Orca/SlimOrca"

    def extract_pair(self, item):
        return _format_messages_pair(item.get("conversations", []))


@register_dataset("openhermes")
class OpenHermesPreparer(_HFSFTPreparer):
    HF_PATH = "teknium/OpenHermes-2.5"

    def extract_pair(self, item):
        return _format_messages_pair(item.get("conversations", []))


@register_dataset("codealpaca")
class CodeAlpacaPreparer(_HFSFTPreparer):
    HF_PATH = "sahil2801/CodeAlpaca-20k"

    def extract_pair(self, item):
        instr = item.get("instruction", "")
        inp = item.get("input", "")
        out = item.get("output", "")
        if not instr or not out:
            return None
        prompt = f"Instruction: {instr}\n" + (f"Input: {inp}\n" if inp else "") + "Code:\n"
        return prompt, out


# ---------------------------------------------------------------------------
# Reasoning / Chain-of-Thought datasets (6 new)
# ---------------------------------------------------------------------------

class _HFReasoningPreparer(_HFSFTPreparer):
    """Formats reasoning datasets with atomic <think>...</think> + \\boxed{answer} and answer_num."""

    def extract_reasoning(self, item: dict) -> tuple[str, str, str] | None:
        raise NotImplementedError

    def extract_pair(self, item: dict) -> tuple[str, str] | None:
        res = self.extract_reasoning(item)
        if not res:
            return None
        return res[0], res[1]

    def prepare(self, cfg):
        from datasets import load_dataset
        from transformer_impl.datasets.tokenizer import train_bpe_tokenizer

        kwargs = {"split": self.HF_SPLIT, "streaming": cfg.get("streaming", False)}
        ds = load_dataset(self.HF_PATH, self.HF_CONFIG, **kwargs) if self.HF_CONFIG else load_dataset(self.HF_PATH, **kwargs)

        max_items = cfg.get("max_train_chunks", self.DEFAULT_MAX_EXAMPLES)
        max_seq_len = cfg.get("max_seq_len", 1024)
        triples = []
        for idx, item in enumerate(ds):
            if max_items and idx >= max_items * 2:
                break
            t = self.extract_reasoning(item)
            if t and t[0].strip() and t[1].strip():
                triples.append(t)
            if max_items and len(triples) >= max_items:
                break

        cache_dir = cfg.get("cache_dir", "./data")
        safe = self.HF_PATH.replace("/", "_")
        tok = train_bpe_tokenizer(
            [p + "\n" + r for p, r, _ in triples[:10000]],
            vocab_size=cfg.get("vocab_size", 8192),
            cache_path=os.path.join(cache_dir, f"{safe}_reasoning_bpe.json"),
        )

        examples = []
        for prompt, response, ans_num in triples:
            p_ids = tok.encode(prompt)
            r_ids = tok.encode(response)
            if tok.eos_token_id is not None:
                r_ids = r_ids + [tok.eos_token_id]
            tokens = p_ids + r_ids
            if len(tokens) <= max_seq_len and len(p_ids) >= 1:
                padded = tokens + [tok.pad_token_id] * (max_seq_len - len(tokens))
                labels = [-100] * len(p_ids) + r_ids + [-100] * (max_seq_len - len(tokens))
                examples.append({
                    "input_ids": padded,
                    "labels": labels[:max_seq_len],
                    "attention_mask": [1] * len(tokens) + [0] * (max_seq_len - len(tokens)),
                    "prompt_ids": p_ids,
                    "text": padded,
                    "question": prompt,
                    "answer": response,
                    "answer_num": str(ans_num or ""),
                })

        n_test = max(1, len(examples) // 10)
        return DatasetOutput(
            train_data=examples[n_test:] or examples,
            test_data=examples[:n_test],
            vocab_size=tok.vocab_size,
            pad_token_id=tok.pad_token_id,
            tokenizer=tok,
        )


@register_dataset("openr1_math")
class OpenR1MathPreparer(_HFReasoningPreparer):
    HF_PATH = "open-r1/OpenR1-Math-220k"
    DEFAULT_MAX_EXAMPLES = 10000

    def extract_reasoning(self, item):
        prob = item.get("problem", "")
        gens = item.get("generations") or []
        ans = str(item.get("answer", "") or "")
        sol = gens[0] if isinstance(gens, list) and gens else (item.get("solution", "") or "")
        if not prob or not sol:
            return None
        if "<think>" not in sol:
            sol = f"<think>\n{sol}\n</think>\n\\boxed{{{ans}}}"
        return f"Problem: {prob}\nAnswer:\n", sol, ans or (extract_math_answer(sol) or "")


@register_dataset("bespoke_stratos")
class BespokeStratosPreparer(_HFReasoningPreparer):
    HF_PATH = "bespokelabs/Bespoke-Stratos-17k"
    DEFAULT_MAX_EXAMPLES = 10000

    def extract_reasoning(self, item):
        pair = _format_messages_pair(item.get("conversations", []))
        if not pair:
            return None
        prompt, resp = pair
        ans = extract_math_answer(resp) or ""
        return prompt, resp, ans


@register_dataset("metamathqa")
class MetaMathQAPreparer(_HFReasoningPreparer):
    HF_PATH = "meta-math/MetaMathQA"
    DEFAULT_MAX_EXAMPLES = 20000

    def extract_reasoning(self, item):
        q = item.get("query", "")
        r = item.get("response", "")
        if not q or not r:
            return None
        ans = extract_math_answer(r) or ""
        sol = f"<think>\n{r}\n</think>\n\\boxed{{{ans}}}" if ans else f"<think>\n{r}\n</think>\n"
        return f"Question: {q}\nAnswer:\n", sol, ans


@register_dataset("numina_math")
class NuminaMathPreparer(_HFReasoningPreparer):
    HF_PATH = "AI-MO/NuminaMath-CoT"
    DEFAULT_MAX_EXAMPLES = 20000

    def extract_reasoning(self, item):
        q = item.get("problem", "")
        s = item.get("solution", "")
        if not q or not s:
            return None
        ans = extract_math_answer(s) or ""
        sol = f"<think>\n{s}\n</think>\n\\boxed{{{ans}}}" if ans else f"<think>\n{s}\n</think>\n"
        return f"Problem: {q}\nAnswer:\n", sol, ans


@register_dataset("orca_math")
class OrcaMathPreparer(_HFReasoningPreparer):
    HF_PATH = "microsoft/orca-math-word-problems-200k"
    DEFAULT_MAX_EXAMPLES = 20000

    def extract_reasoning(self, item):
        q = item.get("question", "")
        a = item.get("answer", "")
        if not q or not a:
            return None
        ans = extract_math_answer(a) or ""
        sol = f"<think>\n{a}\n</think>\n\\boxed{{{ans}}}" if ans else f"<think>\n{a}\n</think>\n"
        return f"Question: {q}\nAnswer:\n", sol, ans


@register_dataset("gsm8k_cot")
class GSM8KCoTPreparer(_HFReasoningPreparer):
    HF_PATH = "openai/gsm8k"
    HF_CONFIG = "main"
    DEFAULT_MAX_EXAMPLES = 7500

    def extract_reasoning(self, item):
        q = item.get("question", "")
        a = item.get("answer", "")
        if not q or not a:
            return None
        m = re.search(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", a)
        ans = m.group(1).replace(",", "") if m else (extract_math_answer(a) or "")
        reasoning = a.split("####")[0].strip() if "####" in a else a.strip()
        sol = f"<think>\n{reasoning}\n</think>\n\\boxed{{{ans}}}"
        return f"Question: {q}\nAnswer:\n", sol, ans


# ---------------------------------------------------------------------------
# Preference / Alignment datasets (2 new)
# ---------------------------------------------------------------------------

@register_dataset("orca_dpo")
class OrcaDPOPreparer(BaseDatasetPreparer):
    def prepare(self, cfg):
        from datasets import load_dataset
        from transformer_impl.datasets.tokenizer import train_bpe_tokenizer

        raw = list(load_dataset("Intel/orca_dpo_pairs", split="train"))
        max_train = cfg.get("max_train_chunks", 12000)
        max_seq_len = cfg.get("max_seq_len", 512)
        if max_train and len(raw) > max_train:
            raw = raw[:max_train]

        texts = [f"{r.get('question','')} {r.get('chosen','')} {r.get('rejected','')}" for r in raw[:5000]]
        tok = train_bpe_tokenizer(
            texts,
            vocab_size=cfg.get("vocab_size", 8192),
            cache_path=os.path.join(cfg.get("cache_dir", "./data"), "orca_dpo_bpe.json"),
        )
        examples = []
        for item in raw:
            p = tok.encode(item.get("question", ""))
            c = tok.encode(item.get("chosen", ""))
            r = tok.encode(item.get("rejected", ""))
            if all(len(t) <= max_seq_len for t in (p, c, r)) and p and c and r:
                examples.append({"prompt": p, "chosen": c, "rejected": r})

        n_test = max(1, len(examples) // 10)
        return DatasetOutput(
            train_data=examples[n_test:] or examples,
            test_data=examples[:n_test],
            vocab_size=tok.vocab_size,
            pad_token_id=tok.pad_token_id,
            tokenizer=tok,
        )


@register_dataset("helpsteer2")
class HelpSteer2Preparer(BaseDatasetPreparer):
    def prepare(self, cfg):
        from datasets import load_dataset
        from transformer_impl.datasets.tokenizer import train_bpe_tokenizer

        raw = list(load_dataset("nvidia/HelpSteer2", split="train"))
        # Group by prompt and pair highest- vs lowest-helpfulness response
        by_prompt: dict[str, list[tuple[float, str]]] = {}
        for item in raw:
            p = item.get("prompt", "")
            resp = item.get("response", "")
            score = float(item.get("helpfulness", 0.0))
            if p and resp:
                by_prompt.setdefault(p, []).append((score, resp))

        pairs = []
        for p, items in by_prompt.items():
            if len(items) < 2:
                continue
            items.sort(key=lambda x: x[0], reverse=True)
            if items[0][0] > items[-1][0]:
                pairs.append((p, items[0][1], items[-1][1]))

        max_train = cfg.get("max_train_chunks", 15000)
        max_seq_len = cfg.get("max_seq_len", 512)
        pairs = pairs[:max_train]

        tok = train_bpe_tokenizer(
            [f"{p} {c} {r}" for p, c, r in pairs[:5000]],
            vocab_size=cfg.get("vocab_size", 8192),
            cache_path=os.path.join(cfg.get("cache_dir", "./data"), "helpsteer2_bpe.json"),
        )
        examples = []
        for p, c, r in pairs:
            pt, ct, rt = tok.encode(p), tok.encode(c), tok.encode(r)
            if all(len(t) <= max_seq_len for t in (pt, ct, rt)) and pt and ct and rt:
                examples.append({"prompt": pt, "chosen": ct, "rejected": rt})

        n_test = max(1, len(examples) // 10)
        return DatasetOutput(
            train_data=examples[n_test:] or examples,
            test_data=examples[:n_test],
            vocab_size=tok.vocab_size,
            pad_token_id=tok.pad_token_id,
            tokenizer=tok,
        )
