import os
import json
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

REASONING_SPECIAL_TOKENS = [
    '<pad>', '<unk>', '<bos>', '<eos>',
    '<think>', '</think>', '<answer>', '</answer>',
]


class CharTokenizer:
    def __init__(self, vocab_list):
        self.vocab_size = len(vocab_list)
        self.id_to_token = {i: c for i, c in enumerate(vocab_list)}
        self.token_to_id = {c: i for i, c in enumerate(vocab_list)}
        self.pad_token_id = self.token_to_id.get('<pad>', 0)
        self.eos_token_id = None
        self.bos_token_id = None
        self.think_start_id = None
        self.think_end_id = None

    def encode(self, text):
        return [self.token_to_id.get(c, self.pad_token_id) for c in text]

    def decode(self, ids):
        return ''.join(self.id_to_token.get(i, '') for i in ids if i != self.pad_token_id)


class BPETokenizer:
    def __init__(self, path=None, vocab_size=4096, split_digits=False):
        self._target_vocab_size = vocab_size
        self.split_digits = bool(split_digits)
        if path and os.path.exists(path):
            self.tokenizer = Tokenizer.from_file(path)
        else:
            self.tokenizer = Tokenizer(models.BPE())
            if self.split_digits:
                self.tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
                    pre_tokenizers.Digits(individual_digits=True),
                    pre_tokenizers.ByteLevel(add_prefix_space=False),
                ])
            else:
                self.tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            self.tokenizer.decoder = decoders.ByteLevel()
            self.tokenizer.post_processor = None
        pad_id = self.tokenizer.token_to_id('<pad>') if self.tokenizer else None
        self.pad_token_id = pad_id if pad_id is not None else 0

    def train(self, texts, cache_path=None, extra_special_tokens=None):
        special_tokens = list(REASONING_SPECIAL_TOKENS)
        if extra_special_tokens:
            for tok in extra_special_tokens:
                if tok not in special_tokens:
                    special_tokens.append(tok)
        trainer = trainers.BpeTrainer(
            vocab_size=self._target_vocab_size,
            special_tokens=special_tokens,
            min_frequency=2,
        )
        if isinstance(texts, str):
            texts = [texts]
        self.tokenizer.train_from_iterator(texts, trainer)
        if cache_path:
            os.makedirs(os.path.dirname(cache_path) if os.path.dirname(cache_path) else '.', exist_ok=True)
            self.tokenizer.save(cache_path)
        pad_id = self.tokenizer.token_to_id('<pad>')
        self.pad_token_id = pad_id if pad_id is not None else 0

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def decode(self, ids, skip_special_tokens=False):
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    @property
    def eos_token_id(self):
        return self.tokenizer.token_to_id('<eos>')

    @property
    def bos_token_id(self):
        return self.tokenizer.token_to_id('<bos>')

    @property
    def think_start_id(self):
        return self.tokenizer.token_to_id('<think>')

    @property
    def think_end_id(self):
        return self.tokenizer.token_to_id('</think>')

    @property
    def vocab_size(self):
        if self.tokenizer:
            try:
                return self.tokenizer.get_vocab_size()
            except Exception:
                pass
        return self._target_vocab_size


def train_bpe_tokenizer(texts, vocab_size=4096, cache_path=None, extra_special_tokens=None, split_digits=False):
    if cache_path and os.path.exists(cache_path):
        tok = BPETokenizer(path=cache_path)
        tok.pad_token_id = tok.tokenizer.token_to_id('<pad>') if tok.tokenizer.token_to_id('<pad>') is not None else 0
        return tok
    tok = BPETokenizer(vocab_size=vocab_size, split_digits=split_digits)
    tok.train(texts, cache_path=cache_path, extra_special_tokens=extra_special_tokens)
    return tok


class HFTokenizerWrapper:
    """Lightweight wrapper around any HuggingFace `tokenizer.json` using `tokenizers` only."""

    def __init__(self, path: str):
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"Tokenizer file not found: {path}")
        self.path = path
        self.tokenizer = Tokenizer.from_file(path)
        self.pad_token_id = self._first_token_id(
            ['<pad>', '[PAD]', '<|padding|>', '<|endoftext|>', '<|eot_id|>', '</s>'], default=0
        )

    def _first_token_id(self, candidates: list[str], default=None):
        for tok in candidates:
            tid = self.tokenizer.token_to_id(tok)
            if tid is not None:
                return tid
        return default

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    @property
    def eos_token_id(self):
        return self._first_token_id(['<eos>', '<|endoftext|>', '<|eot_id|>', '<|im_end|>', '</s>'])

    @property
    def bos_token_id(self):
        return self._first_token_id(['<bos>', '<|begin_of_text|>', '<s>'])

    @property
    def think_start_id(self):
        return self._first_token_id(['<think>'])

    @property
    def think_end_id(self):
        return self._first_token_id(['</think>'])

    @property
    def vocab_size(self) -> int:
        return int(self.tokenizer.get_vocab_size())
