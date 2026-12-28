from dataclasses import dataclass
import math
from typing import Any
import torch
import torch.nn.functional as F
from transformer_impl.verifiers import get_verifier


GPT_WIKITEXT_BASELINES: list[dict[str, Any]] = [
    {"model": "GPT-2 Small", "params": "117M", "train_tokens": "~10B (WebText)", "wt2_word_ppl": 29.41, "wt103_word_ppl": 37.50},
    {"model": "GPT-2 Medium", "params": "345M", "train_tokens": "~10B (WebText)", "wt2_word_ppl": 22.76, "wt103_word_ppl": 26.37},
    {"model": "GPT-2 Large", "params": "762M", "train_tokens": "~10B (WebText)", "wt2_word_ppl": 19.93, "wt103_word_ppl": 22.05},
    {"model": "GPT-2 XL", "params": "1.5B", "train_tokens": "~10B (WebText)", "wt2_word_ppl": 18.34, "wt103_word_ppl": 17.48},
    {"model": "GPT-3 Small", "params": "125M", "train_tokens": "300B", "wt2_word_ppl": None, "wt103_word_ppl": None, "note": "Zero-shot WT not reported in original Table 3.1 (PTB PPL=32.5)"},
    {"model": "GPT-3 175B", "params": "175B", "train_tokens": "300B", "wt2_word_ppl": None, "wt103_word_ppl": None, "note": "Zero-shot PTB PPL=20.5"},
]


@dataclass
class MultipleChoiceExample:
    prompt: str
    choices: list[str]
    label: int


@dataclass
class GenerativeExample:
    prompt: str
    reference: Any


class BenchmarkEvaluator:
    """Zero-shot / few-shot benchmark evaluator (log-likelihood MC & generative pass@1).

    Supports HellaSwag, ARC-Easy, ARC-Challenge, PIQA, MMLU (log-likelihood),
    and GSM8K / MBPP (generative with MathVerifier / CodeVerifier).
    """

    def __init__(self, model, tokenizer, device: str | torch.device = "cpu"):
        self.model = model.eval().to(device)
        self.tokenizer = tokenizer
        self.device = torch.device(device)

    @torch.no_grad()
    def score_continuation_logprob(self, prompt: str, continuation: str, normalize: bool = True) -> float:
        p_ids = self.tokenizer.encode(prompt)
        c_ids = self.tokenizer.encode(continuation)
        if not c_ids:
            return float("-inf")
        max_ctx = min(2048, self.model.cfg.model.position.max_len)
        full_ids = (p_ids + c_ids)[-max_ctx:]
        c_len = min(len(c_ids), max(1, len(full_ids) - 1))
        inp = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        mask = self.model.generate_causal_mask(inp.size(1), self.device)
        logits = self.model(inp, mask=mask)
        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
        targets = inp[:, 1:]
        token_lps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)[0]
        cont_lps = token_lps[-c_len:]
        total = cont_lps.sum().item()
        return total / c_len if normalize else total

    def evaluate_multiple_choice(self, examples: list[MultipleChoiceExample], normalize: bool = True) -> dict[str, float]:
        if not examples:
            return {"accuracy": 0.0, "num_examples": 0}
        correct = 0
        for ex in examples:
            scores = [self.score_continuation_logprob(ex.prompt, ch, normalize=normalize) for ch in ex.choices]
            pred = int(max(range(len(scores)), key=lambda i: scores[i]))
            if pred == ex.label:
                correct += 1
        return {"accuracy": correct / len(examples), "num_examples": float(len(examples))}

    @torch.no_grad()
    def evaluate_generative(
        self,
        examples: list[GenerativeExample],
        verifier_name: str = "math",
        verifier_config: dict | None = None,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
    ) -> dict[str, float]:
        if not examples:
            return {"pass@1": 0.0, "mean_score": 0.0, "num_examples": 0}
        verifier = get_verifier(verifier_name, verifier_config)
        scores = []
        passed = 0
        for ex in examples:
            p_ids = self.tokenizer.encode(ex.prompt)
            inp = torch.tensor([p_ids or [0]], dtype=torch.long, device=self.device)
            out = self.model.generate(
                inp, max_new_tokens=max_new_tokens, temperature=temperature,
                device=self.device, use_cache=True,
            )
            gen_ids = out[0, inp.size(1):].tolist()
            text = self.tokenizer.decode(gen_ids)
            s = float(verifier.verify(text, reference=ex.reference))
            scores.append(s)
            if s >= 1.0 - 1e-6:
                passed += 1
        return {
            "pass@1": passed / len(examples),
            "mean_score": sum(scores) / len(scores),
            "num_examples": float(len(examples)),
        }

    def run_task(self, task_name: str, limit: int = 50, max_new_tokens: int = 128) -> dict[str, float]:
        from datasets import load_dataset
        t = task_name.lower()

        if t == "hellaswag":
            ds = load_dataset("Rowan/hellaswag", split=f"validation[:{limit}]")
            exs = [
                MultipleChoiceExample(prompt=x["ctx"], choices=list(x["endings"]), label=int(x["label"]))
                for x in ds
            ]
            return self.evaluate_multiple_choice(exs)
        if t in ("arc_easy", "arc_challenge"):
            subset = "ARC-Easy" if t == "arc_easy" else "ARC-Challenge"
            ds = load_dataset("allenai/ai2_arc", subset, split=f"test[:{limit}]")
            exs = []
            for x in ds:
                labels = list(x["choices"]["label"])
                texts = list(x["choices"]["text"])
                if x["answerKey"] in labels:
                    exs.append(MultipleChoiceExample(prompt=f"Question: {x['question']}\nAnswer:", choices=texts, label=labels.index(x["answerKey"])))
            return self.evaluate_multiple_choice(exs)
        if t == "piqa":
            ds = load_dataset("ybisk/piqa", split=f"validation[:{limit}]", trust_remote_code=True)
            exs = [
                MultipleChoiceExample(prompt=x["goal"], choices=[x["sol1"], x["sol2"]], label=int(x["label"]))
                for x in ds
            ]
            return self.evaluate_multiple_choice(exs)
        if t == "mmlu":
            ds = load_dataset("cais/mmlu", "all", split=f"test[:{limit}]")
            exs = [
                MultipleChoiceExample(prompt=f"Question: {x['question']}\nAnswer:", choices=list(x["choices"]), label=int(x["answer"]))
                for x in ds
            ]
            return self.evaluate_multiple_choice(exs)
        if t == "gsm8k":
            import re
            ds = load_dataset("openai/gsm8k", "main", split=f"test[:{limit}]")
            exs = []
            for x in ds:
                m = re.search(r"####\s*(-?\d+\.?\d*)", x["answer"])
                ref = m.group(1) if m else x["answer"]
                exs.append(GenerativeExample(prompt=f"Question: {x['question']}\nAnswer:", reference=ref))
            return self.evaluate_generative(exs, verifier_name="math", max_new_tokens=max_new_tokens)
        if t == "mbpp":
            ds = load_dataset("google-research-datasets/mbpp", split=f"test[:{limit}]", trust_remote_code=True)
            exs = [
                GenerativeExample(prompt=f"Write Python code:\n{x['text']}\n", reference=list(x["test_list"]))
                for x in ds
            ]
            return self.evaluate_generative(exs, verifier_name="code", max_new_tokens=max_new_tokens)
        if t in ("wikitext2_ppl", "wikitext103_ppl"):
            subset = "wikitext-2-raw-v1" if t == "wikitext2_ppl" else "wikitext-103-raw-v1"
            try:
                ds = load_dataset("Salesforce/wikitext", subset, split="test")
            except Exception:
                ds = load_dataset("wikitext", subset, split="test")
            texts = [x["text"] for x in ds if isinstance(x.get("text"), str) and x["text"].strip()]
            max_len = min(int(self.model.cfg.dataset.max_seq_len), int(self.model.cfg.model.position.max_len))
            return self.evaluate_perplexity(texts, max_length=max_len, stride=max(1, max_len // 2))

        raise ValueError(f"Unsupported benchmark task: {task_name}")

    @torch.no_grad()
    def evaluate_perplexity(
        self,
        texts: list[str],
        max_length: int = 384,
        stride: int = 192,
        amp_dtype: torch.dtype | None = None,
    ) -> dict[str, float]:
        """Compute strided sliding-window Token PPL, Word-level PPL, and Bits-Per-Byte (BPB)."""
        full_text = "\n\n".join(t for t in texts if t.strip())
        if not full_text:
            return {"token_nll": 0.0, "token_ppl": 0.0, "word_ppl": 0.0, "bpb": 0.0,
                    "num_tokens": 0.0, "num_words": 0.0, "num_bytes": 0.0}

        ids = self.tokenizer.encode(full_text)
        if len(ids) < 2:
            return {"token_nll": 0.0, "token_ppl": 0.0, "word_ppl": 0.0, "bpb": 0.0,
                    "num_tokens": float(len(ids)), "num_words": float(len(full_text.split())),
                    "num_bytes": float(len(full_text.encode("utf-8")))}

        seq_len = len(ids)
        max_length = max(2, min(max_length, self.model.cfg.model.position.max_len))
        stride = max(1, min(stride, max_length))

        input_all = torch.tensor(ids, dtype=torch.long)
        nll_sum = 0.0
        scored_tokens = 0
        prev_end = 0
        use_amp = self.device.type == "cuda"
        dtype = amp_dtype or (torch.bfloat16 if use_amp else torch.float32)

        self.model.eval()
        for begin in range(0, seq_len, stride):
            end = min(begin + max_length, seq_len)
            if end - begin < 2:
                break
            trg_len = end - prev_end
            if trg_len <= 0:
                break
            x = input_all[begin:end].unsqueeze(0).to(self.device)
            mask = self.model.generate_causal_mask(x.size(1), self.device)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=dtype):
                logits = self.model(x, mask=mask)
            shift_logits = logits[:, :-1, :].float()
            shift_targets = x[:, 1:]
            # Score ONLY the newly added target tokens (zero double-counting!)
            valid_trg = min(trg_len, shift_targets.size(1))
            loss_sum = F.cross_entropy(
                shift_logits[:, -valid_trg:, :].reshape(-1, shift_logits.size(-1)),
                shift_targets[:, -valid_trg:].reshape(-1),
                reduction="sum",
            )
            nll_sum += float(loss_sum.item())
            scored_tokens += valid_trg
            prev_end = end
            if end == seq_len:
                break

        token_nll = nll_sum / max(scored_tokens, 1)
        token_ppl = math.exp(min(token_nll, 50.0))

        # Scale words & bytes proportionally to the scored token fraction (usually ~1.0)
        frac = scored_tokens / max(seq_len - 1, 1)
        num_words = max(1.0, len(full_text.split()) * frac)
        num_bytes = max(1.0, len(full_text.encode("utf-8")) * frac)
        word_ppl = math.exp(min(nll_sum / num_words, 50.0))
        bpb = (nll_sum / math.log(2.0)) / num_bytes

        return {
            "token_nll": token_nll,
            "token_ppl": token_ppl,
            "word_ppl": word_ppl,
            "bpb": bpb,
            "num_tokens": float(scored_tokens),
            "num_words": float(num_words),
            "num_bytes": float(num_bytes),
        }
