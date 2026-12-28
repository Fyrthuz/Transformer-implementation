import torch


class StandardKVCache:
    """Standard key-value cache storing (B, H_kv, T, D_k) tensors."""

    def __init__(self):
        self.key: torch.Tensor | None = None
        self.value: torch.Tensor | None = None

    @property
    def seq_len(self) -> int:
        return 0 if self.key is None else self.key.size(2)

    def update(self, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.key is None:
            self.key = key
            self.value = value
        else:
            self.key = torch.cat([self.key, key], dim=2)
            self.value = torch.cat([self.value, value], dim=2)
        return self.key, self.value

    def crop(self, new_len: int):
        if self.key is not None:
            self.key = self.key[:, :, :new_len, :].contiguous()
            self.value = self.value[:, :, :new_len, :].contiguous()

    def select_batch(self, indices: torch.Tensor) -> "StandardKVCache":
        new_cache = StandardKVCache()
        if self.key is not None:
            new_cache.key = self.key.index_select(0, indices)
            new_cache.value = self.value.index_select(0, indices)
        return new_cache

    def reset(self):
        self.key = None
        self.value = None


class LatentKVCache:
    """Compressed latent KV-cache for Multi-Head Latent Attention (MLA).

    Stores compressed latent c_kv of shape (B, T, kv_lora_rank) and
    shared decoupled RoPE key k_pe of shape (B, 1, T, qk_rope_head_dim).
    """

    def __init__(self):
        self.c_kv: torch.Tensor | None = None
        self.k_pe: torch.Tensor | None = None

    @property
    def seq_len(self) -> int:
        return 0 if self.c_kv is None else self.c_kv.size(1)

    def update(self, c_kv: torch.Tensor, k_pe: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.c_kv is None:
            self.c_kv = c_kv
            self.k_pe = k_pe
        else:
            self.c_kv = torch.cat([self.c_kv, c_kv], dim=1)
            self.k_pe = torch.cat([self.k_pe, k_pe], dim=2)
        return self.c_kv, self.k_pe

    def crop(self, new_len: int):
        if self.c_kv is not None:
            self.c_kv = self.c_kv[:, :new_len, :].contiguous()
            self.k_pe = self.k_pe[:, :, :new_len, :].contiguous()

    def select_batch(self, indices: torch.Tensor) -> "LatentKVCache":
        new_cache = LatentKVCache()
        if self.c_kv is not None:
            new_cache.c_kv = self.c_kv.index_select(0, indices)
            new_cache.k_pe = self.k_pe.index_select(0, indices)
        return new_cache

    def reset(self):
        self.c_kv = None
        self.k_pe = None


class SlidingWindowKVCache:
    """Bounded KV-cache keeping the most recent window_size tokens."""

    def __init__(self, window_size: int = 64):
        self.window_size = window_size
        self.key: torch.Tensor | None = None
        self.value: torch.Tensor | None = None
        self.seen_tokens: int = 0

    @property
    def seq_len(self) -> int:
        return self.seen_tokens

    def update(self, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.seen_tokens += key.size(2)
        if self.key is None:
            self.key = key
            self.value = value
        else:
            self.key = torch.cat([self.key, key], dim=2)
            self.value = torch.cat([self.value, value], dim=2)
        if self.key.size(2) > self.window_size:
            self.key = self.key[:, :, -self.window_size:, :].contiguous()
            self.value = self.value[:, :, -self.window_size:, :].contiguous()
        return self.key, self.value

    def crop(self, new_len: int):
        if self.key is None:
            return
        drop = max(0, self.seen_tokens - new_len)
        if drop > 0:
            keep = max(0, self.key.size(2) - drop)
            self.key = self.key[:, :, :keep, :].contiguous() if keep > 0 else None
            self.value = self.value[:, :, :keep, :].contiguous() if keep > 0 else None
            self.seen_tokens = new_len

    def select_batch(self, indices: torch.Tensor) -> "SlidingWindowKVCache":
        new_cache = SlidingWindowKVCache(self.window_size)
        new_cache.seen_tokens = self.seen_tokens
        if self.key is not None:
            new_cache.key = self.key.index_select(0, indices)
            new_cache.value = self.value.index_select(0, indices)
        return new_cache

    def reset(self):
        self.key = None
        self.value = None
        self.seen_tokens = 0


class RecurrentStateCache:
    """State cache for recurrent/SSM layers (Mamba, Mamba-2, SSM, Gated DeltaNet, LinearAttention)."""

    def __init__(self, states: dict[str, torch.Tensor] | None = None, seq_len: int = 0):
        self.states: dict[str, torch.Tensor] = states or {}
        self.seen_tokens: int = seq_len

    @property
    def seq_len(self) -> int:
        return self.seen_tokens

    def update(self, new_tokens: int, **states):
        self.states.update(states)
        self.seen_tokens += new_tokens

    def crop(self, new_len: int):
        # Note: recurrent states cannot be trivially inverted without snapshots;
        # callers using speculative decoding on pure recurrent layers should snapshot states.
        if new_len < self.seen_tokens:
            self.seen_tokens = new_len

    def select_batch(self, indices: torch.Tensor) -> "RecurrentStateCache":
        selected = {k: v.index_select(0, indices) for k, v in self.states.items() if torch.is_tensor(v)}
        return RecurrentStateCache(states=selected, seq_len=self.seen_tokens)

    def reset(self):
        self.states.clear()
        self.seen_tokens = 0

    def clone(self) -> "RecurrentStateCache":
        return RecurrentStateCache(
            states={k: v.clone() for k, v in self.states.items() if torch.is_tensor(v)},
            seq_len=self.seen_tokens,
        )


class ModelCache:
    """Container holding per-layer caches (including optional nested loop caches for LoopedTransformer)."""

    def __init__(self, num_layers: int):
        self.layers: list = [None] * num_layers

    def __getitem__(self, idx: int):
        return self.layers[idx]

    def __setitem__(self, idx: int, value):
        self.layers[idx] = value

    def __len__(self) -> int:
        return len(self.layers)

    @property
    def seq_len(self) -> int:
        for layer in self.layers:
            if layer is None:
                continue
            if hasattr(layer, "seq_len"):
                return layer.seq_len
            if isinstance(layer, list):
                for sub in layer:
                    if sub is not None and hasattr(sub, "seq_len"):
                        return sub.seq_len
        return 0

    def crop(self, new_len: int):
        for layer in self.layers:
            if layer is None:
                continue
            if hasattr(layer, "crop"):
                layer.crop(new_len)
            elif isinstance(layer, list):
                for sub in layer:
                    if sub is not None and hasattr(sub, "crop"):
                        sub.crop(new_len)

    def select_batch(self, indices: torch.Tensor) -> "ModelCache":
        new_cache = ModelCache(len(self.layers))
        for i, layer in enumerate(self.layers):
            if layer is None:
                new_cache[i] = None
            elif hasattr(layer, "select_batch"):
                new_cache[i] = layer.select_batch(indices)
            elif isinstance(layer, list):
                new_cache[i] = [
                    sub.select_batch(indices) if (sub is not None and hasattr(sub, "select_batch")) else None
                    for sub in layer
                ]
        return new_cache

    def reset(self):
        for i in range(len(self.layers)):
            if self.layers[i] is not None and hasattr(self.layers[i], "reset"):
                self.layers[i].reset()
            self.layers[i] = None
