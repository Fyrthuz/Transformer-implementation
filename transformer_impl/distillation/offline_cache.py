"""Offline top-K teacher logit precomputation for low-VRAM white-box distillation."""
import os
import torch


@torch.no_grad()
def precompute_teacher_topk_logits(
    teacher_model,
    dataset_items: list,
    pad_token_id: int = 0,
    top_k: int = 64,
    batch_size: int = 8,
    device: str | torch.device = "cpu",
    amp_dtype: torch.dtype | None = torch.bfloat16,
    teacher_num_loops: int | None = None,
    test_items: list | None = None,
    max_samples: int | None = None,
    output_path: str | None = None,
) -> dict:
    """Compute and optionally save compact (int32 idx, float16 val) top-K teacher logits.

    Stores shifted next-token predictions of shape `(T - 1, K)` aligned to `input_ids[:, :-1]`.
    """
    dev = torch.device(device)
    teacher_model = teacher_model.to(dev).eval()
    use_amp = dev.type == "cuda" and amp_dtype is not None

    def _run_split(items: list, limit: int | None):
        selected = items[:limit] if limit is not None else items
        out_records = []
        for start in range(0, len(selected), batch_size):
            chunk = selected[start: start + batch_size]
            seqs = []
            labels_list = []
            has_labels = False
            for item in chunk:
                if isinstance(item, dict):
                    raw = item.get("input_ids", item.get("text"))
                    lbl = item.get("labels")
                    if lbl is not None:
                        has_labels = True
                else:
                    raw = item
                    lbl = None
                if isinstance(raw, torch.Tensor):
                    raw = raw.tolist()
                if isinstance(lbl, torch.Tensor):
                    lbl = lbl.tolist()
                seqs.append(list(raw))
                labels_list.append(list(lbl) if lbl is not None else None)

            max_t = max(len(s) for s in seqs)
            if max_t < 2:
                continue
            padded_ids = [s + [pad_token_id] * (max_t - len(s)) for s in seqs]
            inp = torch.tensor(padded_ids, dtype=torch.long, device=dev)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype or torch.bfloat16):
                if hasattr(teacher_model, "generate_causal_mask"):
                    mask = teacher_model.generate_causal_mask(inp.size(1), dev)
                    logits = teacher_model(inp, mask=mask, num_loops=teacher_num_loops)
                else:
                    attn_mask = (inp != pad_token_id).long()
                    logits = teacher_model(input_ids=inp, attention_mask=attn_mask).logits

            shift_logits = logits[:, :-1, :].float()
            k = min(int(top_k), shift_logits.size(-1))
            topk_vals, topk_ids = torch.topk(shift_logits, k=k, dim=-1)
            topk_ids_cpu = topk_ids.to(dtype=torch.int32, device="cpu")
            topk_vals_cpu = topk_vals.to(dtype=torch.float16, device="cpu")

            for i, s in enumerate(seqs):
                orig_t = len(s)
                rec = {
                    "input_ids": torch.tensor(padded_ids[i][:orig_t], dtype=torch.long),
                    "teacher_topk_ids": topk_ids_cpu[i, : max(1, orig_t - 1)].contiguous(),
                    "teacher_topk_vals": topk_vals_cpu[i, : max(1, orig_t - 1)].contiguous(),
                }
                if has_labels and labels_list[i] is not None:
                    rec["labels"] = torch.tensor(labels_list[i][:orig_t], dtype=torch.long)
                out_records.append(rec)
        return out_records

    train_records = _run_split(dataset_items, max_samples)
    test_records = _run_split(test_items, min(len(test_items), max(8, (max_samples or len(test_items)) // 5))) if test_items else []

    vocab_size = int(getattr(teacher_model, "vocab_size", 0) or getattr(getattr(teacher_model, "config", None), "vocab_size", 0))
    payload = {
        "train": train_records,
        "test": test_records,
        "top_k": int(top_k),
        "vocab_size": vocab_size,
    }
    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        torch.save(payload, output_path)
        print(
            f"  [OfflineKD] saved {len(train_records)} train + {len(test_records)} test top-{top_k} "
            f"logit caches -> {output_path}"
        )
    return payload
