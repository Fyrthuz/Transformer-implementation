#!/usr/bin/env python3
import argparse
import sys
import os
import math
import itertools
import torch
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transformer_impl.config import (
    config_from_cli, parse_cli_overrides, make_run_name, ExperimentConfig,
    AttentionConfig, FFNConfig, PositionConfig, ModelConfig, TrainConfig, DatasetConfig, LossConfig,
)
from transformer_impl.model import Transformer
from transformer_impl.train import train_model
from transformer_impl.generate import generate_text
from transformer_impl.datasets import get_dataset_preparer
from transformer_impl.attention import ATTENTION_REGISTRY
from transformer_impl.ffn import FFN_REGISTRY
from transformer_impl.position import POSITION_REGISTRY
from transformer_impl.norm import NORM_REGISTRY, RMSNorm
from transformer_impl.verifiers import VERIFIER_REGISTRY
from transformer_impl.datasets import DATASET_REGISTRY

from transformer_impl.trainers import PreTrainer, SFTTrainer, RewardModelTrainer, DPOTrainer, PPOTrainer, GRPOTrainer, DistillTrainer


def _build_dataset_cfg(cfg):
    return {
        'tokenization': cfg.dataset.tokenization,
        'max_seq_len': cfg.dataset.max_seq_len,
        'train_stride': cfg.dataset.train_stride,
        'vocab_size': cfg.dataset.vocab_size,
        'cache_dir': cfg.dataset.cache_dir,
        'max_train_chunks': cfg.dataset.max_train_chunks,
        'max_test_chunks': cfg.dataset.max_test_chunks,
        'packing': getattr(cfg.dataset, 'packing', False),
        'path': getattr(cfg.dataset, 'path', None),
        'tokenizer_path': getattr(cfg.dataset, 'tokenizer_path', None),
        'extra_jsonl_path': getattr(cfg.dataset, 'extra_jsonl_path', None),
        'offline_only': getattr(cfg.dataset, 'offline_only', False),
        'seed': getattr(cfg, 'seed', 42),
    }


def initialize_weights(m, d_model):
    # Preserve PEFT adapter zero-init for lora_B / kaiming init for lora_A
    from transformer_impl.peft.utils import PEFT_CLASSES
    if isinstance(m, PEFT_CLASSES):
        return
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            torch.nn.init.constant_(m.bias, 0)
    elif isinstance(m, torch.nn.LayerNorm):
        torch.nn.init.constant_(m.weight, 1.0)
        torch.nn.init.constant_(m.bias, 0)
    elif isinstance(m, RMSNorm):
        torch.nn.init.constant_(m.weight, 1.0)
    elif isinstance(m, torch.nn.Embedding):
        torch.nn.init.normal_(m.weight, mean=0, std=d_model ** -0.5)


def cmd_train(args):
    overrides = parse_cli_overrides(args.overrides)
    cfg = config_from_cli(args.config, overrides)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(cfg.seed)
    if 'name' not in overrides:
        cfg.name = make_run_name(cfg, prefix="train")

    print(f"\n{'='*60}")
    print(f"Experiment: {cfg.name}")
    print(f"Attention: {cfg.model.attention.type} | FFN: {cfg.model.ffn.type} | Position: {cfg.model.position.type}")
    print(f"Dataset: {cfg.dataset.name} | Tokenization: {cfg.dataset.tokenization}")
    print(f"{'='*60}\n")

    dataset_preparer_cls = get_dataset_preparer(cfg.dataset.name)
    dataset_output = dataset_preparer_cls().prepare(_build_dataset_cfg(cfg))

    cfg_model = cfg.model
    cfg_model_dict = {
        'attention': {'type': cfg_model.attention.type, 'num_heads': cfg_model.attention.num_heads,
                       'num_kv_heads': cfg_model.attention.num_kv_heads,
                       'window_size': cfg_model.attention.window_size,
                       'dilation': cfg_model.attention.dilation,
                       'd_state': cfg_model.attention.d_state,
                       'expand_factor': cfg_model.attention.expand_factor,
                       'd_conv': cfg_model.attention.d_conv,
                       'scale_attention': cfg_model.attention.scale_attention},
        'ffn': {'type': cfg_model.ffn.type, 'd_ff': cfg_model.ffn.d_ff,
                'num_experts': cfg_model.ffn.num_experts, 'top_k': cfg_model.ffn.top_k},
        'position': {'type': cfg_model.position.type, 'max_len': cfg_model.position.max_len,
                     'rope_theta': cfg_model.position.rope_theta},
        'd_model': cfg_model.d_model,
        'num_layers': cfg_model.num_layers,
        'dropout': cfg_model.dropout,
    }

    model = Transformer(cfg, dataset_output.vocab_size).to(device)
    model.apply(lambda m: initialize_weights(m, cfg.model.d_model))

    best_loss, best_ppl = train_model(model, cfg, dataset_output, device)

    print(f"\n{'='*60}")
    print(f"Experiment '{cfg.name}' completed!")
    print(f"Best Test Loss: {best_loss:.4f} | Best Perplexity: {best_ppl:.2f}")
    print(f"Logs: runs/")
    print(f"{'='*60}\n")


def cmd_generate(args):
    overrides = parse_cli_overrides(args.overrides)
    cfg = config_from_cli(args.config, overrides)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if getattr(args, "tokenizer", None):
        from transformer_impl.datasets.tokenizer import BPETokenizer
        tokenizer = BPETokenizer(path=args.tokenizer)
        vocab_size = tokenizer.vocab_size
    else:
        dataset_preparer_cls = get_dataset_preparer(cfg.dataset.name)
        dataset_cfg = {
            'tokenization': cfg.dataset.tokenization,
            'max_seq_len': cfg.dataset.max_seq_len,
            'vocab_size': cfg.dataset.vocab_size,
            'cache_dir': cfg.dataset.cache_dir,
            'train_stride': cfg.dataset.train_stride,
        }
        dataset_output = dataset_preparer_cls().prepare(dataset_cfg)
        tokenizer = dataset_output.tokenizer
        vocab_size = dataset_output.vocab_size

    model = Transformer(cfg, vocab_size).to(device)
    if args.model_path and os.path.exists(args.model_path):
        from transformer_impl.utils.checkpointing import load_checkpoint_with_adaptation
        load_checkpoint_with_adaptation(args.model_path, model, device)
    else:
        print("Warning: no model path provided or file not found. Using random weights.")

    model.eval()
    if getattr(args, "tools", False):
        from transformer_impl.agents import AgentLoop, get_tool_pack
        reg = get_tool_pack(getattr(args, "tool_pack", "cyber"))
        prompt = args.prompt
        if "Tools:" not in prompt:
            prompt = f"System: {reg.format_system_prompt()}\n{prompt}"
        loop = AgentLoop(
            model, tokenizer, registry=reg, device=device,
            max_turns=getattr(args, "max_tool_calls", 3) + 1,
            max_new_tokens_per_turn=args.max_chars,
        )
        trace = loop.run(prompt, temperature=args.temperature, top_p=getattr(args, "top_p", None), num_loops=getattr(args, "num_loops", None))
        print(f"--- Agent Trace ({trace.num_turns} turns, {len(trace.tool_calls)} tool calls) ---\n{trace.full_text}\n--- Final Answer ---\n{trace.final_answer}")
    elif getattr(args, "reasoning", False):
        from transformer_impl.inference import ReasoningGenerator
        rg = ReasoningGenerator(model, tokenizer, device=device)
        if getattr(args, "best_of_n", 1) > 1:
            res = rg.generate_best_of_n(
                args.prompt,
                n=args.best_of_n,
                temperature=args.temperature,
                min_think_tokens=getattr(args, "min_think_tokens", 0),
                max_think_tokens=getattr(args, "max_think_tokens", args.max_chars),
                num_loops=getattr(args, "num_loops", None),
            )
        else:
            res = rg.generate_with_budget_forcing(
                args.prompt,
                min_think_tokens=getattr(args, "min_think_tokens", 0),
                max_think_tokens=getattr(args, "max_think_tokens", args.max_chars),
                temperature=args.temperature,
                num_loops=getattr(args, "num_loops", None),
            )
        print(f"--- Thinking ({res.think_tokens} tok) ---\n{res.thinking}\n--- Answer ---\n{res.answer}")
        if res.extracted_answer is not None:
            print(f"[Extracted]: {res.extracted_answer}")
        if res.votes:
            print(f"[Votes]: {res.votes}")
    elif getattr(args, "speculative", False) and model.mtp_head is not None:
        from transformer_impl.inference import speculative_generate
        prompt_ids = torch.tensor([tokenizer.encode(args.prompt)], device=device)
        out_ids, stats = speculative_generate(
            model, prompt_ids, max_new_tokens=args.max_chars,
            temperature=args.temperature, device=device,
        )
        print(tokenizer.decode(out_ids[0, prompt_ids.size(1):].tolist()))
        print(f"\n[Speculative stats] {stats}")
    else:
        generate_text(
            model, tokenizer,
            prompt=args.prompt,
            max_chars=args.max_chars,
            temperature=args.temperature,
            device=device,
            use_cache=not getattr(args, "no_cache", False),
            top_k=getattr(args, "top_k", None),
            top_p=getattr(args, "top_p", None),
            num_loops=getattr(args, "num_loops", None),
        )


def _setup_model_and_data(args, cfg, device):
    dataset_preparer_cls = get_dataset_preparer(cfg.dataset.name)
    dataset_output = dataset_preparer_cls().prepare(_build_dataset_cfg(cfg))
    model = Transformer(cfg, dataset_output.vocab_size).to(device)
    model.apply(lambda m: initialize_weights(m, cfg.model.d_model))
    return model, dataset_output


def _load_model(path, model, device):
    if path and os.path.exists(path):
        from transformer_impl.utils.checkpointing import load_checkpoint_with_adaptation
        load_checkpoint_with_adaptation(path, model, device)
    return model


def cmd_stage_train(stage_name, TrainerClass, args):
    overrides = parse_cli_overrides(args.overrides)
    cfg = config_from_cli(args.config, overrides)
    setattr(getattr(cfg, stage_name, cfg.training), 'enabled', True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(cfg.seed)

    if 'name' not in overrides:
        cfg.name = make_run_name(cfg, prefix=stage_name)

    print(f"\n{'='*60}")
    print(f"Stage: {stage_name.upper()} — {cfg.name}")
    print(f"Attention: {cfg.model.attention.type} | FFN: {cfg.model.ffn.type} | Position: {cfg.model.position.type}")
    print(f"Dataset: {cfg.dataset.name}")
    print(f"{'='*60}\n")

    model, dataset_output = _setup_model_and_data(args, cfg, device)
    if args.model_path:
        model = _load_model(args.model_path, model, device)

    trainer = TrainerClass(cfg, model, dataset_output, device)
    trainer.train()
    print(f"\nVer resultados en TensorBoard:")
    print(f"  tensorboard --logdir runs/")


def cmd_pretrain(args):
    from transformer_impl.trainers import PreTrainer
    cmd_stage_train('pretrain', PreTrainer, args)


def cmd_sft(args):
    from transformer_impl.trainers import SFTTrainer
    cmd_stage_train('sft', SFTTrainer, args)


def cmd_train_rm(args):
    from transformer_impl.trainers import RewardModelTrainer
    cmd_stage_train('reward_model', RewardModelTrainer, args)


def cmd_dpo(args):
    from transformer_impl.trainers import DPOTrainer
    cmd_stage_train('dpo', DPOTrainer, args)


def cmd_ppo(args):
    from transformer_impl.trainers import PPOTrainer
    cmd_stage_train('ppo', PPOTrainer, args)


def cmd_grpo(args):
    from transformer_impl.trainers import GRPOTrainer
    cmd_stage_train('grpo', GRPOTrainer, args)


def cmd_distill(args):
    from transformer_impl.trainers import DistillTrainer
    cmd_stage_train('distill', DistillTrainer, args)


def cmd_precompute_logits(args):
    from transformer_impl.distillation import precompute_teacher_topk_logits
    overrides = parse_cli_overrides(args.overrides)
    cfg = config_from_cli(args.config, overrides)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset_preparer_cls = get_dataset_preparer(cfg.dataset.name)
    ds = dataset_preparer_cls().prepare(_build_dataset_cfg(cfg))
    teacher_cfg = config_from_cli(args.teacher_config, overrides) if args.teacher_config else cfg
    teacher = Transformer(teacher_cfg, ds.vocab_size).to(device)
    if args.teacher_path and os.path.exists(args.teacher_path):
        _load_model(args.teacher_path, teacher, device)
    else:
        raise FileNotFoundError(f"Teacher checkpoint not found: {args.teacher_path}")
    amp_dtype = torch.bfloat16 if device.type == 'cuda' else None
    precompute_teacher_topk_logits(
        teacher,
        ds.train_data,
        pad_token_id=ds.pad_token_id,
        top_k=args.top_k,
        batch_size=args.batch_size,
        device=device,
        amp_dtype=amp_dtype,
        teacher_num_loops=args.teacher_num_loops,
        test_items=ds.test_data,
        max_samples=args.max_samples,
        output_path=args.output,
    )


def cmd_build_cve_index(args):
    from transformer_impl.agents.cve_store import build_cve_sqlite_index
    info = build_cve_sqlite_index(output_path=args.output, limit=args.limit, batch_size=args.batch_size)
    print(f"\nCVE SQLite index ready: {info}\n")


def cmd_prepare_dataset(args):
    overrides = parse_cli_overrides(args.overrides)
    cfg = config_from_cli(args.config, overrides)
    preparer = get_dataset_preparer(cfg.dataset.name)()
    ds = preparer.prepare(_build_dataset_cfg(cfg))
    n_train = len(ds.train_data)
    n_test = len(ds.test_data)
    toks = n_train * cfg.dataset.max_seq_len
    print(
        f"\nPrepared dataset '{cfg.dataset.name}': train={n_train:,}, test={n_test:,}, "
        f"vocab={ds.vocab_size:,}, max_seq_len={cfg.dataset.max_seq_len}, "
        f"approx_train_tokens={toks / 1e6:.2f}M\n"
    )


def cmd_fetch_hackerone(args):
    from transformer_impl.datasets.hackerone_api import HackerOnePublicFetcher
    fetcher = HackerOnePublicFetcher(delay_seconds=args.delay)
    records, report = fetcher.fetch_and_sanitize(
        limit=args.limit,
        query_string=args.query,
        output_path=args.output,
    )
    print(f"\nFetched & sanitized {len(records)} live HackerOne reports ({report.summary()})\n")


def cmd_distill_data(args):
    import random as _random
    from transformer_impl.distillation import TeacherSyntheticGenerator
    from transformer_impl.datasets.cybersecurity import _gen_verifiable_cyber_item
    from transformer_impl.verifiers import get_verifier

    rng = _random.Random(args.seed)
    gen = TeacherSyntheticGenerator(
        base_url=args.endpoint,
        model=args.model,
        api_key=args.api_key,
        temperature=args.temperature,
        dry_run=args.dry_run,
    )
    if args.task == "cyber_agent":
        from transformer_impl.datasets.cyber_agent import _gen_agent_scenario
        seeds = [_gen_agent_scenario(rng, i) for i in range(args.samples)]
        verifier = get_verifier("cyber_agent") if args.verify else None
        gen.generate_agent_dataset(
            seeds, verifier=verifier, min_score=args.min_score, output_path=args.output
        )
        return

    seeds = [_gen_verifiable_cyber_item(rng, i) for i in range(args.samples)]
    for s in seeds:
        s["question"] = s["prompt"]
    verifier = get_verifier("cyber") if args.verify else None
    if args.task == "cyber_dpo":
        gen.generate_dpo_dataset(seeds, verifier=verifier, output_path=args.output)
    else:
        gen.generate_sft_dataset(
            seeds,
            task=args.task,
            verifier=verifier,
            min_score=args.min_score,
            samples_per_prompt=args.samples_per_prompt,
            output_path=args.output,
        )


def cmd_quantize(args):
    from transformer_impl.quantization import (
        quantize_model_rtn, quantize_model_awq, quantize_model_gptq,
        save_quantized_model, model_memory_bytes,
    )
    overrides = parse_cli_overrides(args.overrides)
    cfg = config_from_cli(args.config, overrides)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, ds = _setup_model_and_data(args, cfg, device)
    if args.model_path and os.path.exists(args.model_path):
        model = _load_model(args.model_path, model, device)
    model.eval()

    orig_mb = model_memory_bytes(model) / (1024 ** 2)
    if args.method == 'rtn':
        qmodel = quantize_model_rtn(model, bits=args.bits, group_size=args.group_size)
    else:
        calib = []
        for item in ds.test_data[:args.calib_samples]:
            ids = item.get('input_ids', item.get('text')) if isinstance(item, dict) else item
            if ids is not None:
                calib.append(torch.tensor(ids, dtype=torch.long).unsqueeze(0))
        if not calib:
            calib = [torch.randint(0, ds.vocab_size, (1, min(64, cfg.dataset.max_seq_len)))]
        if args.method == 'awq':
            qmodel = quantize_model_awq(model, calib, bits=args.bits, group_size=args.group_size, device=device)
        else:
            qmodel = quantize_model_gptq(model, calib, bits=args.bits, group_size=args.group_size, device=device)

    q_mb = model_memory_bytes(qmodel) / (1024 ** 2)
    save_quantized_model(qmodel, args.output, metadata={
        'method': args.method, 'bits': args.bits, 'group_size': args.group_size,
        'orig_mb': orig_mb, 'quant_mb': q_mb,
    })
    print(f"\nQuantized ({args.method.upper()} {args.bits}-bit): {orig_mb:.2f} MB -> {q_mb:.2f} MB | saved to {args.output}\n")


def cmd_serve(args):
    from transformer_impl.inference import InferenceEngine
    from transformer_impl.serving import run_server
    overrides = parse_cli_overrides(args.overrides)
    cfg = config_from_cli(args.config, overrides)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if getattr(args, "tokenizer", None):
        from transformer_impl.datasets.tokenizer import BPETokenizer
        tokenizer = BPETokenizer(path=args.tokenizer)
        model = Transformer(cfg, tokenizer.vocab_size).to(device)
    else:
        model, ds = _setup_model_and_data(args, cfg, device)
        tokenizer = ds.tokenizer
    if args.model_path and os.path.exists(args.model_path):
        model = _load_model(args.model_path, model, device)
    model.eval()
    engine = InferenceEngine(model, tokenizer, device=device, max_batch_size=args.max_batch_size)
    display_host = "localhost" if args.host == "0.0.0.0" else args.host
    print(f"\n{'='*60}")
    print(f"  Mini-ChatGPT Web UI : http://{display_host}:{args.port}/")
    print(f"  OpenAI Chat API     : http://{display_host}:{args.port}/v1/chat/completions")
    print(f"  OpenAPI Docs        : http://{display_host}:{args.port}/docs")
    print(f"  Model               : {cfg.name} (device={device})")
    print(f"{'='*60}\n")
    run_server(engine, host=args.host, port=args.port, model_name=cfg.name)


def cmd_benchmark(args):
    from transformer_impl.eval import BenchmarkEvaluator
    overrides = parse_cli_overrides(args.overrides)
    cfg = config_from_cli(args.config, overrides)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, ds = _setup_model_and_data(args, cfg, device)
    if args.model_path and os.path.exists(args.model_path):
        model = _load_model(args.model_path, model, device)
    ev = BenchmarkEvaluator(model, ds.tokenizer, device=device)
    tasks = [t.strip() for t in args.tasks.split(',') if t.strip()]
    print(f"\n{'='*55}\n  Benchmarks — {cfg.name}\n{'='*55}")
    for task in tasks:
        res = ev.run_task(task, limit=args.limit, max_new_tokens=args.max_new_tokens)
        print(f"  {task:<18s}: {res}")
    print(f"{'='*55}\n")


def cmd_pipeline(args):
    import yaml
    with open(args.config) as f:
        pipeline_cfg = yaml.safe_load(f)

    stages = pipeline_cfg.get('stages', [])
    if not stages:
        print("No stages defined in pipeline config")
        return

    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pipeline_name = pipeline_cfg.get('name', 'pipeline')
    print(f"\n{'='*60}")
    print(f"Pipeline: {pipeline_name} [{timestamp}]")
    print(f"Stages: {len(stages)}")
    print(f"{'='*60}\n")

    model = None
    checkpoint_path = None
    vocab_size = None

    for i, stage in enumerate(stages):
        stage_name = stage.get('name', f"Stage {i+1}")
        command = stage.get('command', '')
        config_path = stage.get('config', '')

        if not command or not config_path:
            print(f"  [SKIP] {stage_name}: missing command or config")
            continue

        print(f"\n{'='*60}")
        print(f"[{i+1}/{len(stages)}] {stage_name} ({command.upper()})")
        print(f"{'='*60}")

        ckpt = None
        if checkpoint_path and os.path.exists(checkpoint_path):
            ckpt = checkpoint_path
        elif args.model_path and os.path.exists(args.model_path):
            ckpt = args.model_path

        stage_args = type('Args', (), {
            'config': config_path,
            'model_path': ckpt,
            'overrides': args.overrides,
        })()

        overrides = parse_cli_overrides(stage_args.overrides)
        cfg = config_from_cli(stage_args.config, overrides)
        setattr(getattr(cfg, command, cfg.training), 'enabled', True)
        if 'name' not in overrides:
            cfg.name = make_run_name(cfg, prefix=f"{pipeline_name}_s{i+1:02d}_{command}", timestamp=timestamp)
        else:
            cfg.name = overrides['name']

        torch.manual_seed(cfg.seed)

        dataset_preparer_cls = get_dataset_preparer(cfg.dataset.name)
        dataset_output = dataset_preparer_cls().prepare(_build_dataset_cfg(cfg))

        if model is None:
            model = Transformer(cfg, dataset_output.vocab_size).to(device)
            model.apply(lambda m: initialize_weights(m, cfg.model.d_model))
        else:
            model = model.to(device)
            # Sync runtime stage toggle (e.g. gradient_checkpointing enabled for DPO/GRPO)
            if hasattr(model, "cfg") and hasattr(model.cfg, "model"):
                model.cfg.model.gradient_checkpointing = cfg.model.gradient_checkpointing
        if vocab_size is not None and vocab_size != dataset_output.vocab_size:
            model.output_layer = torch.nn.Linear(model.cfg.model.d_model, dataset_output.vocab_size).to(device)
            model.vocab_size = dataset_output.vocab_size
            print(f"  Resized output layer to vocab_size={dataset_output.vocab_size}")

        if stage_args.model_path and model is not None:
            from transformer_impl.utils.checkpointing import load_checkpoint_with_adaptation
            load_checkpoint_with_adaptation(stage_args.model_path, model, device)

        vocab_size = dataset_output.vocab_size
        trainer_map = {
            'pretrain': PreTrainer,
            'sft': SFTTrainer,
            'distill': DistillTrainer,
            'reward_model': RewardModelTrainer,
            'dpo': DPOTrainer,
            'ppo': PPOTrainer,
            'grpo': GRPOTrainer,
        }

        TrainerClass = trainer_map.get(command)
        if TrainerClass is None:
            print(f"  [ERROR] Unknown command: {command}")
            continue

        try:
            trainer = TrainerClass(cfg, model, dataset_output, device)
            trainer.train()
        except Exception as e:
            print(f"\n  [ERROR] Stage '{stage_name}' failed: {e}")
            import traceback
            traceback.print_exc()
            if 'trainer' in dir():
                trainer.cleanup()
                del trainer
            torch.cuda.empty_cache()
            continue

        trainer.cleanup()
        del trainer
        torch.cuda.empty_cache()

        checkpoint_path = f'runs/{cfg.name}/checkpoints/best_model.pt'

    print(f"\n{'='*60}")
    print(f"Pipeline '{pipeline_name}' completed! {len(stages)} stages executed.")
    print(f"{'='*60}")
    print(f"\nVer resultados en TensorBoard:")
    print(f"  tensorboard --logdir runs/")
    print()


def cmd_sweep(args):
    import yaml, json, time
    from datetime import datetime

    with open(args.config) as f:
        sweep_cfg = yaml.safe_load(f)

    param_grid = {}
    non_sweep_keys = {'name', 'strategy', 'max_combinations', 'repetitions'}
    sweep_meta = {k: sweep_cfg.get('sweep', {}).get(k) for k in non_sweep_keys}

    for key, values in sweep_cfg.get('sweep', {}).items():
        if key not in non_sweep_keys and isinstance(values, list):
            param_grid[key] = values

    keys = list(param_grid.keys())
    combos = list(itertools.product(*param_grid.values()))
    max_combos = sweep_meta.get('max_combinations', 500)
    if len(combos) > max_combos:
        print(f"Limiting from {len(combos)} to {max_combos} combinations")
        combos = combos[:max_combos]

    print(f"\nSweep: {sweep_meta.get('name', args.config)}")
    print(f"Total combinations: {len(combos)}")
    print(f"Parameters: {keys}")
    print()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    all_results = []

    for idx, combo in enumerate(combos):
        overrides = {}
        for k, v in zip(keys, combo):
            parts = k.split('.')
            d = overrides
            for p in parts[:-1]:
                d = d.setdefault(p, {})
            d[parts[-1]] = v

        cfg = config_from_cli(args.config, overrides)
        cfg.name = f"sweep_{idx:03d}"

        torch.manual_seed(cfg.seed + idx)
        start = time.time()

        label = f"{' × '.join(str(v) for v in combo)}"
        sys.stdout.write(f"[{idx+1}/{len(combos)}] {label} ... ")
        sys.stdout.flush()

        try:
            dataset_preparer_cls = get_dataset_preparer(cfg.dataset.name)
            dataset_cfg = {
                'tokenization': cfg.dataset.tokenization,
                'max_seq_len': cfg.dataset.max_seq_len,
                'train_stride': cfg.dataset.train_stride,
                'vocab_size': cfg.dataset.vocab_size,
                'cache_dir': cfg.dataset.cache_dir,
                'max_train_chunks': cfg.dataset.max_train_chunks,
                'max_test_chunks': cfg.dataset.max_test_chunks,
                'packing': getattr(cfg.dataset, 'packing', False),
            }
            dataset_output = dataset_preparer_cls().prepare(dataset_cfg)

            model = Transformer(cfg, dataset_output.vocab_size).to(device)
            model.apply(lambda m: initialize_weights(m, cfg.model.d_model))

            params = sum(p.numel() for p in model.parameters())
            writer = SummaryWriter(f'runs/{cfg.name}')
            best_loss, best_ppl = train_model(model, cfg, dataset_output, device, writer=writer)

            elapsed = time.time() - start
            all_results.append((combo, best_loss, best_ppl, params, elapsed, True))
            print(f"loss={best_loss:.4f}  ppl={best_ppl:.1f}  params={params/1e3:.1f}K  {elapsed:.1f}s")

        except Exception as e:
            import traceback
            elapsed = time.time() - start
            all_results.append((combo, 0, 0, 0, elapsed, False))
            print(f"ERROR: {e}")
            traceback.print_exc()
            print()

    # ---- Ranking ----
    passed = sum(1 for r in all_results if r[5])
    failed = len(all_results) - passed

    print(f"\n{'='*90}")
    print(f"  SWEEP RANKING — Best configurations by Test Perplexity")
    print(f"{'='*90}")
    print(f"  Total: {len(all_results)} | Passed: {passed} | Failed: {failed}")
    print()

    successful = [r for r in all_results if r[5]]
    successful.sort(key=lambda x: x[2])

    print(f"  {'Rank':>4s}  {'Config':<50s}  {'Loss':>8s}  {'PPL':>8s}  {'Params':>8s}  {'Time':>6s}")
    print(f"  {'-'*4}  {'-'*50}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*6}")
    for rank, (combo, loss, ppl, params, elapsed, _) in enumerate(successful[:30], 1):
        label = ' × '.join(str(v) for v in combo)
        print(f"  {rank:4d}  {label:<50s}  {loss:8.4f}  {ppl:8.2f}  {params/1e3:7.1f}K  {elapsed:5.1f}s")
    if len(successful) > 30:
        print(f"  {'...':>4s}  ({len(successful) - 30} more not shown)")

    # ---- Export JSON ----
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_name = sweep_meta.get('name', os.path.splitext(os.path.basename(args.config))[0])
    out_path = f"sweep_{sweep_name}_{timestamp}.json"
    out = {
        'config': sweep_cfg,
        'results': [
            {
                'combo': list(combo),
                'test_loss': loss,
                'test_ppl': ppl,
                'params': params,
                'time_s': elapsed,
                'success': ok,
            }
            for combo, loss, ppl, params, elapsed, ok in all_results
        ],
        'ranking': [
            {
                'rank': r + 1,
                'combo': list(c), 'test_loss': l, 'test_ppl': p,
                'params': pa, 'time_s': e,
            }
            for r, (c, l, p, pa, e, _) in enumerate(successful)
        ],
    }
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults exported to: {out_path}\n")


def cmd_list(args):
    print("\nAvailable Attention Mechanisms:")
    for name in sorted(ATTENTION_REGISTRY.keys()):
        print(f"  - {name}")

    print("\nAvailable FFN Types:")
    for name in sorted(FFN_REGISTRY.keys()):
        print(f"  - {name}")

    print("\nAvailable Position Encodings:")
    for name in sorted(POSITION_REGISTRY.keys()):
        print(f"  - {name}")

    print("\nAvailable Normalization Layers:")
    for name in sorted(NORM_REGISTRY.keys()):
        print(f"  - {name}")

    print("\nAvailable GRPO Verifiers:")
    for name in sorted(VERIFIER_REGISTRY.keys()):
        print(f"  - {name}")

    from transformer_impl.agents import TOOL_PACK_REGISTRY
    print("\nAvailable Tool Packs:")
    for name in sorted(TOOL_PACK_REGISTRY.keys()):
        print(f"  - {name}")

    print("\nAvailable Architectures: standard, looped (fixed | act | ponder), hybrid (layer_pattern)")
    print("Available Residuals: standard, mhc (Manifold-Constrained Hyper-Connections)")
    print("Available PEFT Methods: lora, dora, qlora (NF4)")
    print("Available Quantization Methods: rtn (int8/int4), awq (int4/int8), gptq (int4/int8)")
    print("Available Distributed Strategies: ddp, fsdp, tp, pp (gpipe | 1f1b)")

    from transformer_impl.datasets import DATASET_CATEGORIES
    print(f"\nAvailable Datasets ({len(DATASET_REGISTRY)} total):")
    categorized = set()
    for cat, names in DATASET_CATEGORIES.items():
        present = [n for n in names if n in DATASET_REGISTRY]
        if present:
            print(f"  [{cat}] ({len(present)}): {', '.join(present)}")
            categorized.update(present)
    extras = sorted(n for n in DATASET_REGISTRY if n not in categorized)
    if extras:
        print(f"  [Other] ({len(extras)}): {', '.join(extras)}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Transformer Implementation - Experiment Runner")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    def _add_stage_parser(name, help_text):
        p = subparsers.add_parser(name, help=help_text)
        p.add_argument('-c', '--config', type=str, default=None, help='Path to YAML config file')
        p.add_argument('-m', '--model-path', type=str, default=None, help='Path to pretrained model checkpoint')
        p.add_argument('overrides', nargs='*', help='Config overrides: key=value')
        return p

    train_parser = subparsers.add_parser('train', help='Train a model')
    train_parser.add_argument('-c', '--config', type=str, default=None, help='Path to YAML config file')
    train_parser.add_argument('overrides', nargs='*', help='Config overrides: key=value')

    gen_parser = subparsers.add_parser('generate', help='Generate text with trained model')
    gen_parser.add_argument('-c', '--config', type=str, default=None, help='Path to YAML config file')
    gen_parser.add_argument('-m', '--model-path', type=str, default='best_model.pt', help='Path to model checkpoint')
    gen_parser.add_argument('--tokenizer', type=str, default=None, help='Path to cached BPE tokenizer JSON (skips dataset reload)')
    gen_parser.add_argument('-p', '--prompt', type=str, default='BAPTISTA:\n', help='Text prompt')
    gen_parser.add_argument('-t', '--temperature', type=float, default=0.7, help='Sampling temperature')
    gen_parser.add_argument('-n', '--max-chars', type=int, default=500, help='Max tokens to generate')
    gen_parser.add_argument('--top-k', type=int, default=None, help='Top-k sampling')
    gen_parser.add_argument('--top-p', type=float, default=None, help='Nucleus top-p sampling')
    gen_parser.add_argument('--no-cache', action='store_true', help='Disable KV-cache during generation')
    gen_parser.add_argument('--num-loops', type=int, default=None, help='Override num_loops for LoopedTransformer')
    gen_parser.add_argument('--speculative', action='store_true', help='Use MTP speculative decoding if available')
    gen_parser.add_argument('--reasoning', action='store_true', help='Use ReasoningGenerator with budget forcing')
    gen_parser.add_argument('--min-think-tokens', type=int, default=0, help='Min thinking tokens (budget forcing)')
    gen_parser.add_argument('--max-think-tokens', type=int, default=128, help='Max thinking tokens (budget forcing)')
    gen_parser.add_argument('--best-of-n', type=int, default=1, help='Self-consistency majority vote over N traces')
    gen_parser.add_argument('--tools', action='store_true', help='Enable multi-turn defensive cybersecurity AgentLoop tools')
    gen_parser.add_argument('--tool-pack', type=str, default='cyber', help='Registered tool pack name from TOOL_PACK_REGISTRY')
    gen_parser.add_argument('--max-tool-calls', type=int, default=3, help='Max tool calls when --tools is enabled')
    gen_parser.add_argument('overrides', nargs='*', help='Config overrides: key=value')

    _add_stage_parser('pretrain', 'Pre-training from scratch on large corpus')
    _add_stage_parser('sft', 'Supervised fine-tuning on instruction data')
    _add_stage_parser('train_rm', 'Train a Bradley-Terry Reward Model for PPO')
    _add_stage_parser('dpo', 'Direct Preference Optimization alignment')
    _add_stage_parser('ppo', 'PPO alignment with reward model')
    _add_stage_parser('grpo', 'Group Relative Policy Optimization for reasoning')
    _add_stage_parser('distill', 'White-box Knowledge Distillation (local, offline_logits, hf)')

    pl_parser = subparsers.add_parser('precompute_logits', help='Precompute offline top-K teacher logits')
    pl_parser.add_argument('-c', '--config', type=str, required=True, help='Student/dataset YAML config')
    pl_parser.add_argument('--teacher-config', type=str, default=None, help='Optional teacher YAML config')
    pl_parser.add_argument('--teacher-path', type=str, required=True, help='Path to teacher checkpoint')
    pl_parser.add_argument('--top-k', type=int, default=64)
    pl_parser.add_argument('--batch-size', type=int, default=8)
    pl_parser.add_argument('--max-samples', type=int, default=512)
    pl_parser.add_argument('--teacher-num-loops', type=int, default=None)
    pl_parser.add_argument('-o', '--output', type=str, default='data/teacher_topk_logits.pt')
    pl_parser.add_argument('overrides', nargs='*', help='Config overrides: key=value')

    dd_parser = subparsers.add_parser('distill_data', help='Generate black-box/CoT distilled JSONL via OpenAI-compatible teacher')
    dd_parser.add_argument('--endpoint', type=str, default='http://localhost:11434/v1')
    dd_parser.add_argument('--model', type=str, default='qwen2.5:14b')
    dd_parser.add_argument('--api-key', type=str, default=None)
    dd_parser.add_argument('--task', choices=['cyber_cot', 'cyber_sft', 'cyber_dpo', 'cyber_agent'], default='cyber_cot')
    dd_parser.add_argument('--samples', type=int, default=100)
    dd_parser.add_argument('--samples-per-prompt', type=int, default=2)
    dd_parser.add_argument('--min-score', type=float, default=0.8)
    dd_parser.add_argument('--temperature', type=float, default=0.4)
    dd_parser.add_argument('--verify', action='store_true', help='Enable CyberTaskVerifier rejection sampling')
    dd_parser.add_argument('--dry-run', action='store_true', help='Use deterministic offline mock responses')
    dd_parser.add_argument('--seed', type=int, default=42)
    dd_parser.add_argument('-o', '--output', type=str, default='data/cyber_distilled.jsonl')

    cve_parser = subparsers.add_parser('build_cve_index', help='Build local SQLite index of NVD CVE/CVSS/CWE records')
    cve_parser.add_argument('-o', '--output', type=str, default='data/cve_index.sqlite')
    cve_parser.add_argument('--limit', type=int, default=None)
    cve_parser.add_argument('--batch-size', type=int, default=5000)

    pd_parser = subparsers.add_parser('prepare_dataset', help='Pre-parse and cache a registered dataset to disk')
    pd_parser.add_argument('-c', '--config', type=str, required=True, help='Path to YAML config file')
    pd_parser.add_argument('overrides', nargs='*', help='Config overrides: key=value')

    h1_parser = subparsers.add_parser('fetch_hackerone', help='Politely fetch & sanitize recent public HackerOne reports')
    h1_parser.add_argument('--limit', type=int, default=50)
    h1_parser.add_argument('--query', type=str, default='disclosed:true')
    h1_parser.add_argument('--delay', type=float, default=0.35)
    h1_parser.add_argument('-o', '--output', type=str, default='data/hackerone_live_sanitized.jsonl')

    q_parser = subparsers.add_parser('quantize', help='Quantize a model checkpoint (RTN, AWQ, GPTQ)')
    q_parser.add_argument('-c', '--config', type=str, required=True, help='Path to YAML config file')
    q_parser.add_argument('-m', '--model-path', type=str, default=None, help='Path to checkpoint')
    q_parser.add_argument('--method', choices=['rtn', 'awq', 'gptq'], default='rtn')
    q_parser.add_argument('--bits', type=int, choices=[4, 8], default=4)
    q_parser.add_argument('--group-size', type=int, default=128)
    q_parser.add_argument('--calib-samples', type=int, default=16)
    q_parser.add_argument('-o', '--output', type=str, default='quantized_model.pt')
    q_parser.add_argument('overrides', nargs='*', help='Config overrides: key=value')

    srv_parser = subparsers.add_parser('serve', help='Serve model via OpenAI-compatible REST API')
    srv_parser.add_argument('-c', '--config', type=str, required=True, help='Path to YAML config file')
    srv_parser.add_argument('-m', '--model-path', type=str, default=None, help='Path to checkpoint')
    srv_parser.add_argument('--tokenizer', type=str, default=None, help='Path to cached BPE tokenizer JSON (instant startup)')
    srv_parser.add_argument('--host', type=str, default='0.0.0.0')
    srv_parser.add_argument('--port', type=int, default=8000)
    srv_parser.add_argument('--max-batch-size', type=int, default=16)
    srv_parser.add_argument('overrides', nargs='*', help='Config overrides: key=value')

    bench_parser = subparsers.add_parser('benchmark', help='Evaluate checkpoint on LLM benchmarks')
    bench_parser.add_argument('-c', '--config', type=str, required=True, help='Path to YAML config file')
    bench_parser.add_argument('-m', '--model-path', type=str, default=None, help='Path to checkpoint')
    bench_parser.add_argument('--tasks', type=str, default='hellaswag,arc_easy,mmlu,gsm8k')
    bench_parser.add_argument('--limit', type=int, default=50)
    bench_parser.add_argument('--max-new-tokens', type=int, default=128)
    bench_parser.add_argument('overrides', nargs='*', help='Config overrides: key=value')

    pipeline_parser = subparsers.add_parser('pipeline', help='Run multi-stage training pipeline')
    pipeline_parser.add_argument('-c', '--config', type=str, required=True, help='Path to pipeline YAML config')
    pipeline_parser.add_argument('-m', '--model-path', type=str, default=None, help='Path to initial model checkpoint')
    pipeline_parser.add_argument('overrides', nargs='*', help='Config overrides: key=value')

    sweep_parser = subparsers.add_parser('sweep', help='Run grid search sweep')
    sweep_parser.add_argument('-c', '--config', type=str, required=True, help='Path to sweep YAML config')

    list_parser = subparsers.add_parser('list', help='List available components')

    args = parser.parse_args()

    if args.command == 'train':
        cmd_train(args)
    elif args.command == 'generate':
        cmd_generate(args)
    elif args.command == 'pretrain':
        cmd_pretrain(args)
    elif args.command == 'sft':
        cmd_sft(args)
    elif args.command == 'train_rm':
        cmd_train_rm(args)
    elif args.command == 'dpo':
        cmd_dpo(args)
    elif args.command == 'ppo':
        cmd_ppo(args)
    elif args.command == 'grpo':
        cmd_grpo(args)
    elif args.command == 'distill':
        cmd_distill(args)
    elif args.command == 'precompute_logits':
        cmd_precompute_logits(args)
    elif args.command == 'distill_data':
        cmd_distill_data(args)
    elif args.command == 'build_cve_index':
        cmd_build_cve_index(args)
    elif args.command == 'prepare_dataset':
        cmd_prepare_dataset(args)
    elif args.command == 'fetch_hackerone':
        cmd_fetch_hackerone(args)
    elif args.command == 'quantize':
        cmd_quantize(args)
    elif args.command == 'serve':
        cmd_serve(args)
    elif args.command == 'benchmark':
        cmd_benchmark(args)
    elif args.command == 'pipeline':
        cmd_pipeline(args)
    elif args.command == 'sweep':
        cmd_sweep(args)
    elif args.command == 'list':
        cmd_list(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
