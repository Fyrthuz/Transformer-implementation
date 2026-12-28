import torch
import torch.nn.functional as F


class TransformerLMEvalWrapper:
    """Adapter exposing Transformer models to EleutherAI lm-eval-harness API.

    Can be instantiated directly even when lm-eval is not installed; subclasses
    lm_eval.api.model.LM dynamically when lm_eval is available.
    """

    def __init__(self, model, tokenizer, device: str | torch.device = "cpu", max_length: int | None = None):
        self.model = model.eval().to(device)
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self._max_length = max_length or min(2048, model.cfg.model.position.max_len)

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def eot_token_id(self) -> int:
        return getattr(self.tokenizer, "eos_token_id", getattr(self.tokenizer, "pad_token_id", 0))

    @torch.no_grad()
    def _score_pair(self, context: str, continuation: str) -> tuple[float, bool]:
        c_ids = self.tokenizer.encode(context) if context else [self.eot_token_id]
        t_ids = self.tokenizer.encode(continuation)
        if not t_ids:
            return 0.0, True
        full = (c_ids + t_ids)[-self._max_length:]
        inp = torch.tensor([full], dtype=torch.long, device=self.device)
        mask = self.model.generate_causal_mask(inp.size(1), self.device)
        logits = self.model(inp, mask=mask)
        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
        targets = inp[:, 1:]
        k = min(len(t_ids), targets.size(1))
        tok_lps = log_probs[0, -k:].gather(-1, targets[0, -k:].unsqueeze(-1)).squeeze(-1)
        greedy_toks = log_probs[0, -k:].argmax(dim=-1)
        is_greedy = bool(torch.equal(greedy_toks, targets[0, -k:]))
        return float(tok_lps.sum().item()), is_greedy

    def loglikelihood(self, requests) -> list[tuple[float, bool]]:
        results = []
        for req in requests:
            ctx, cont = req.args if hasattr(req, "args") else req
            results.append(self._score_pair(ctx, cont))
        return results

    def loglikelihood_rolling(self, requests) -> list[float]:
        results = []
        for req in requests:
            text = req.args[0] if hasattr(req, "args") else req[0]
            lp, _ = self._score_pair("", text)
            results.append(lp)
        return results

    @torch.no_grad()
    def generate_until(self, requests) -> list[str]:
        outputs = []
        for req in requests:
            ctx, gen_kwargs = req.args if hasattr(req, "args") else req
            max_gen = int(gen_kwargs.get("max_gen_toks", 64))
            until = gen_kwargs.get("until", [])
            ids = self.tokenizer.encode(ctx) or [self.eot_token_id]
            inp = torch.tensor([ids], dtype=torch.long, device=self.device)
            out = self.model.generate(inp, max_new_tokens=max_gen, temperature=0.0, device=self.device, use_cache=True)
            text = self.tokenizer.decode(out[0, inp.size(1):].tolist())
            for stop in until:
                if stop and stop in text:
                    text = text.split(stop, 1)[0]
            outputs.append(text)
        return outputs
