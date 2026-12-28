import yaml
import copy
from dataclasses import dataclass, field, asdict
from typing import Literal, Any, get_origin, get_args


@dataclass
class AttentionConfig:
    type: Literal[
        "mha", "mqa", "gqa", "linear", "window", "dilated", "global_local",
        "mamba", "ssm", "mla", "diff_attn", "mamba2", "gated_deltanet",
    ] = "mha"
    num_heads: int = 8
    num_kv_heads: int | None = None
    window_size: int | None = None
    dilation: int | None = None
    d_state: int = 16
    expand_factor: int = 2
    d_conv: int = 4
    scale_attention: bool = True
    use_flash_attention: bool = True
    qk_norm: bool = False
    # MLA params
    kv_lora_rank: int = 64
    q_lora_rank: int | None = None
    qk_nope_head_dim: int | None = None
    qk_rope_head_dim: int = 32
    v_head_dim: int | None = None
    absorb_weights: bool = False
    # Mamba-2 / Gated DeltaNet params
    headdim: int = 32
    chunk_size: int = 64
    ngroups: int = 1
    num_v_heads: int | None = None


@dataclass
class FFNConfig:
    type: Literal["standard", "swiglu", "gated", "moe", "deepseek_moe", "expert_choice_moe"] = "standard"
    d_ff: int = 1024
    activation: str = "gelu"
    num_experts: int = 8
    top_k: int = 2
    # Advanced MoE params
    expert_type: str = "swiglu"
    num_shared_experts: int = 1
    expert_d_ff: int | None = None
    router_z_loss_coef: float = 0.001
    aux_loss_free: bool = True
    bias_update_speed: float = 0.001
    capacity_factor: float | None = None
    router_jitter: float = 0.0


@dataclass
class PositionConfig:
    type: Literal["sinusoidal", "rope", "yarn", "alibi", "none"] = "sinusoidal"
    max_len: int = 5000
    rope_theta: float = 10000.0
    yarn_scale: float = 2.0
    original_max_len: int = 512
    apply_to_qk: bool = True


@dataclass
class LoopedConfig:
    prelude_layers: int = 1
    core_layers: int = 1
    coda_layers: int = 1
    num_loops: int = 4
    halting_type: Literal["fixed", "act", "ponder"] = "fixed"
    act_threshold: float = 0.99
    ponder_cost_coef: float = 0.01
    ponder_prior: float = 0.5
    input_injection: Literal["add", "gated", "none"] = "gated"
    step_embedding: bool = True
    bptt_steps: int | None = None


@dataclass
class PEFTConfig:
    enabled: bool = False
    method: Literal["lora", "dora", "qlora"] = "lora"
    r: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["w_q", "w_k", "w_v", "w_o", "w_dkv", "w_uk", "w_uv", "w1", "w2", "w3"]
    )
    quant_block_size: int = 64


@dataclass
class DistributedConfig:
    strategy: Literal["none", "ddp", "fsdp", "tp", "pp"] = "none"
    tp_size: int = 1
    pp_size: int = 1
    pp_schedule: Literal["gpipe", "1f1b"] = "1f1b"
    num_microbatches: int = 4
    fsdp_sharding: str = "full"


@dataclass
class LossConfig:
    type: Literal["cross_entropy", "nll", "mse", "focal"] = "cross_entropy"
    label_smoothing: float = 0.025
    ignore_index: str = "auto"
    moe_load_balance_coef: float = 0.01
    focal_gamma: float | None = None


@dataclass
class TrainingStageMixin:
    gradient_accumulation_steps: int = 1
    mixed_precision: str | None = "bf16"
    logging: str = "tensorboard"
    log_interval: int = 10
    save_steps: int = 1000
    eval_steps: int = 1000
    warmup_steps: int = 0
    max_steps: int = 100000
    save_total_limit: int = 3
    auto_budget: bool = False
    tokens_per_param: float | None = None
    target_epochs: float | None = None
    max_epochs_warning: float = 4.0


@dataclass
class PretrainConfig(TrainingStageMixin):
    enabled: bool = False
    warmup_steps: int = 2000
    max_steps: int = 100000
    gradient_accumulation_steps: int = 1
    mixed_precision: str | None = "bf16"
    logging: str = "tensorboard"
    save_steps: int = 1000
    eval_steps: int = 1000
    log_interval: int = 10
    save_total_limit: int = 3
    resume_from: str | None = None
    streaming: bool = False


@dataclass
class SFTConfig(TrainingStageMixin):
    enabled: bool = False
    loss_on_response_only: bool = True
    packing: bool = True
    gradient_accumulation_steps: int = 1
    mixed_precision: str | None = None
    logging: str = "tensorboard"
    log_interval: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    warmup_steps: int = 0
    max_steps: int = 100000


@dataclass
class RewardModelConfig(TrainingStageMixin):
    enabled: bool = False
    margin: float = 0.0
    gradient_accumulation_steps: int = 1
    mixed_precision: str | None = None
    logging: str = "tensorboard"
    log_interval: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    warmup_steps: int = 0
    max_steps: int = 5000


@dataclass
class DPOConfig(TrainingStageMixin):
    enabled: bool = False
    beta: float = 0.1
    average_log_prob: bool = False
    gradient_accumulation_steps: int = 1
    mixed_precision: str | None = None
    logging: str = "tensorboard"
    log_interval: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    warmup_steps: int = 0
    max_steps: int = 100000


@dataclass
class PPOConfig(TrainingStageMixin):
    enabled: bool = False
    kl_coef: float = 0.02
    clip_range: float = 0.2
    vf_coef: float = 0.5
    max_gen_length: int = 256
    reward_model_path: str | None = None
    gamma: float = 1.0
    gae_lambda: float = 0.95
    normalize_rewards: bool = True
    gradient_accumulation_steps: int = 1
    mixed_precision: str | None = None
    logging: str = "tensorboard"
    log_interval: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    warmup_steps: int = 0
    max_steps: int = 100000


@dataclass
class DistillConfig(TrainingStageMixin):
    enabled: bool = False
    teacher_type: Literal["local", "offline_logits", "hf"] = "local"
    teacher_config: str | None = None
    teacher_model_path: str | None = None
    teacher_hf_model: str | None = None
    teacher_num_loops: int | None = None
    offline_logits_path: str | None = None
    kd_mode: Literal["forward_kl", "reverse_kl", "jsd"] = "forward_kl"
    temperature: float = 2.0
    alpha: float = 0.5
    top_k: int = 64
    hidden_loss_coef: float = 0.0
    hidden_loss_metric: Literal["cosine", "mse"] = "cosine"
    loss_on_response_only: bool = True
    gradient_accumulation_steps: int = 1
    mixed_precision: str | None = "bf16"
    logging: str = "tensorboard"
    log_interval: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    warmup_steps: int = 0
    max_steps: int = 100000


@dataclass
class GRPOConfig(TrainingStageMixin):
    enabled: bool = False
    group_size: int = 8
    epsilon: float = 0.2
    kl_coef: float = 0.01
    max_gen_length: int = 1024
    reward_fn: str = "exact_match"
    reward_fn_config: dict | None = None
    dr_grpo: bool = False
    think_len_bonus: float = 0.0
    eval_reasoning_samples: int = 20
    enable_tools: bool = False
    max_tool_calls: int = 3
    tool_pack: str = "cyber"
    gradient_accumulation_steps: int = 1
    mixed_precision: str | None = None
    logging: str = "tensorboard"
    log_interval: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    warmup_steps: int = 0
    max_steps: int = 100000


@dataclass
class ModelConfig:
    d_model: int = 256
    num_layers: int = 4
    dropout: float = 0.1
    attention_dropout: float | None = None
    ffn_dropout: float | None = None
    embedding_dropout: float | None = None
    stochastic_depth: float = 0.0
    norm_type: str = "layernorm"
    norm_placement: Literal["pre", "post", "sandwich"] = "pre"
    tie_word_embeddings: bool = False
    gradient_checkpointing: bool = False
    architecture: Literal["standard", "looped"] = "standard"
    residual_type: Literal["standard", "mhc"] = "standard"
    hc_expansion_rate: int = 4
    hc_sinkhorn_iters: int = 10
    mtp_num_heads: int = 0
    mtp_loss_coef: float = 0.3
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    ffn: FFNConfig = field(default_factory=FFNConfig)
    position: PositionConfig = field(default_factory=PositionConfig)
    looped: LoopedConfig = field(default_factory=LoopedConfig)
    layer_pattern: list[dict[str, Any]] | None = None


@dataclass
class DatasetConfig:
    name: str = "tinyshakespeare"
    path: str | None = None
    tokenization: str = "bpe"
    vocab_size: int = 4096
    max_seq_len: int = 128
    train_stride: int = 16
    cache_dir: str = "./data"
    max_train_chunks: int = 35000
    max_test_chunks: int = 2000
    packing: bool = False
    tokenizer_path: str | None = None
    extra_jsonl_path: str | None = None
    offline_only: bool = False


@dataclass
class TrainConfig:
    batch_size: int = 64
    num_epochs: int = 30
    learning_rate: float = 0.0005
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    scheduler: str = "cosine"
    early_stop_patience: int = 0
    warmup_steps: int | None = None
    max_steps: int | None = None
    gradient_accumulation_steps: int | None = None
    mixed_precision: str | None = None
    save_steps: int | None = None
    eval_steps: int | None = None
    logging: str | None = None
    resume_from: str | None = None
    compile_model: bool = False
    fused_adamw: bool = True
    tf32: bool = True
    num_workers: int = 0
    pin_memory: bool = True
    loss: LossConfig = field(default_factory=LossConfig)


@dataclass
class ExperimentConfig:
    name: str = "default"
    model: ModelConfig = field(default_factory=ModelConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    reward_model: RewardModelConfig = field(default_factory=RewardModelConfig)
    dpo: DPOConfig = field(default_factory=DPOConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    distill: DistillConfig = field(default_factory=DistillConfig)
    peft: PEFTConfig = field(default_factory=PEFTConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    seed: int = 42


def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _coerce(value, target_type):
    if target_type is float and isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    if target_type is int and isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return value
    if target_type in (float, int) and isinstance(value, bool):
        return int(value) if target_type is int else float(value)
    return value


def dict_to_dataclass(dc_type, data: dict):
    field_types = {}
    for f in dc_type.__dataclass_fields__.values():
        field_types[f.name] = f.type

    kwargs = {}
    for key, value in data.items():
        if key not in field_types:
            continue
        ft = field_types[key]
        origin = get_origin(ft)
        if origin is list:
            kwargs[key] = copy.deepcopy(value)
        elif hasattr(ft, '__dataclass_fields__') and isinstance(value, dict):
            kwargs[key] = dict_to_dataclass(ft, value)
        elif isinstance(value, dict):
            args = get_args(ft)
            matched = False
            for a in args:
                if hasattr(a, '__dataclass_fields__'):
                    kwargs[key] = dict_to_dataclass(a, value)
                    matched = True
                    break
            if not matched:
                kwargs[key] = copy.deepcopy(value)
        else:
            kwargs[key] = _coerce(value, ft)
    return dc_type(**kwargs)


def resolve_layer_model_config(model_cfg: ModelConfig, layer_idx: int) -> ModelConfig:
    """Resolve per-layer ModelConfig by applying model_cfg.layer_pattern overrides if set."""
    if not model_cfg.layer_pattern:
        return model_cfg
    override = model_cfg.layer_pattern[layer_idx % len(model_cfg.layer_pattern)]
    if not override:
        return model_cfg
    base_dict = asdict(model_cfg)
    base_dict.pop("layer_pattern", None)
    merged = deep_merge(base_dict, override)
    merged["layer_pattern"] = None
    return dict_to_dataclass(ModelConfig, merged)


def config_from_dict(data: dict) -> ExperimentConfig:
    return dict_to_dataclass(ExperimentConfig, data)


def config_from_yaml(path: str) -> ExperimentConfig:
    data = load_yaml(path)
    return config_from_dict(data)


def config_from_cli(yaml_path: str | None = None, overrides: dict | None = None) -> ExperimentConfig:
    base = {}
    if yaml_path:
        base = load_yaml(yaml_path)
    if overrides:
        base = deep_merge(base, overrides)
    return config_from_dict(base)


def parse_cli_overrides(args: list[str]) -> dict:
    result = {}
    for arg in args:
        if "=" not in arg:
            continue
        key, value = arg.split("=", 1)
        parts = key.split(".")
        d = result
        for part in parts[:-1]:
            if part not in d:
                d[part] = {}
            d = d[part]
        try:
            parsed = yaml.safe_load(value)
            d[parts[-1]] = parsed
        except Exception:
            d[parts[-1]] = value
    return result


def make_run_name(cfg, prefix="", timestamp=None):
    from datetime import datetime
    arch = f"{cfg.model.attention.type}_{cfg.model.ffn.type}_{cfg.model.position.type}"
    dims = f"d{cfg.model.d_model}l{cfg.model.num_layers}"
    ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    parts = [p for p in [prefix, arch, dims, ts] if p]
    return "_".join(parts)


def flatten_config(cfg: ExperimentConfig, prefix="") -> dict[str, Any]:
    flat = {}
    for key, value in asdict(cfg).items():
        if isinstance(value, dict):
            flat.update(flatten_dict(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def flatten_dict(d: dict, prefix="") -> dict[str, Any]:
    flat = {}
    for key, value in d.items():
        if isinstance(value, dict):
            flat.update(flatten_dict(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat
