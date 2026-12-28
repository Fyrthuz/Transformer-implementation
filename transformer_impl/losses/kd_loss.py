"""Knowledge Distillation (KD) losses: dense KL/JSD, sparse top-K KL/JSD, and hidden alignment."""
import torch
import torch.nn.functional as F


def _compute_divergence(
    log_p_s: torch.Tensor,
    p_s: torch.Tensor,
    log_p_t: torch.Tensor,
    p_t: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Per-position divergence over last dimension (unscaled by T^2)."""
    if mode == "forward_kl":
        # KL(p_T || p_S) = sum p_T * (log p_T - log p_S)
        return F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1)
    if mode == "reverse_kl":
        # KL(p_S || p_T) = sum p_S * (log p_S - log p_T)
        return F.kl_div(log_p_t, p_s, reduction="none").sum(dim=-1)
    if mode == "jsd":
        # 0.5 * (KL(p_T || m) + KL(p_S || m))
        m = (0.5 * (p_t + p_s)).clamp_min(1e-12)
        log_m = m.log()
        kl_t_m = F.kl_div(log_m, p_t, reduction="none").sum(dim=-1)
        kl_s_m = F.kl_div(log_m, p_s, reduction="none").sum(dim=-1)
        return 0.5 * (kl_t_m + kl_s_m)
    raise ValueError(f"Unsupported kd mode: {mode}. Expected one of 'forward_kl', 'reverse_kl', 'jsd'.")


def kd_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor | None = None,
    temperature: float = 2.0,
    alpha: float = 0.5,
    mode: str = "forward_kl",
    ignore_index: int = -100,
    return_metrics: bool = False,
):
    """Compute white-box knowledge distillation loss combined with optional CE loss.

    Args:
        student_logits: (B, T, V) or (N, V)
        teacher_logits: same shape as student_logits
        targets: optional (B, T) or (N,) token IDs for CE loss and masking ignored positions
        temperature: softmax temperature T > 0
        alpha: weight on KD loss; (1 - alpha) weight on CE loss when targets are given
        mode: 'forward_kl' | 'reverse_kl' | 'jsd'
        ignore_index: token ID masked out of both KD and CE losses
        return_metrics: if True, returns (total_loss, metrics_dict)
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"student_logits shape {tuple(student_logits.shape)} != teacher_logits shape {tuple(teacher_logits.shape)}"
        )

    s_f = student_logits.float()
    t_f = teacher_logits.detach().float()
    vocab_size = s_f.size(-1)

    log_p_s = F.log_softmax(s_f / temperature, dim=-1)
    p_s = log_p_s.exp()
    log_p_t = F.log_softmax(t_f / temperature, dim=-1)
    p_t = log_p_t.exp()

    per_pos_kd = _compute_divergence(log_p_s, p_s, log_p_t, p_t, mode=mode) * (temperature ** 2)

    valid_mask = None
    if targets is not None:
        valid_mask = targets != ignore_index
        valid_f = valid_mask.float()
        denom = valid_f.sum()
        if denom > 0:
            kd_loss = (per_pos_kd * valid_f).sum() / denom
        else:
            kd_loss = s_f.sum() * 0.0
    else:
        kd_loss = per_pos_kd.mean()

    if targets is not None and alpha < 1.0:
        if valid_mask is not None and valid_mask.any():
            ce_loss = F.cross_entropy(
                s_f.reshape(-1, vocab_size),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
        else:
            ce_loss = s_f.sum() * 0.0
        total_loss = alpha * kd_loss + (1.0 - alpha) * ce_loss
    else:
        ce_loss = torch.zeros((), device=student_logits.device, dtype=torch.float32)
        total_loss = kd_loss

    if not return_metrics:
        return total_loss

    with torch.no_grad():
        s_top1 = s_f.argmax(dim=-1)
        t_top1 = t_f.argmax(dim=-1)
        agree = (s_top1 == t_top1).float()
        if valid_mask is not None:
            denom = valid_mask.float().sum()
            top1_agree = float(((agree * valid_mask.float()).sum() / denom).item()) if denom > 0 else 0.0
        else:
            top1_agree = float(agree.mean().item())
        metrics = {
            "kd_loss": float(kd_loss.detach().item()),
            "ce_loss": float(ce_loss.detach().item()),
            "top1_agreement": top1_agree,
        }
    return total_loss, metrics


def sparse_topk_kd_loss(
    student_logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_values: torch.Tensor,
    targets: torch.Tensor | None = None,
    temperature: float = 2.0,
    alpha: float = 0.5,
    mode: str = "forward_kl",
    ignore_index: int = -100,
    return_metrics: bool = False,
):
    """Compute KD loss over teacher's cached top-K logits without materializing (B, T, V).

    Args:
        student_logits: (B, T, V) or (N, V)
        topk_indices: (B, T, K) or (N, K) int32/long indices
        topk_values: (B, T, K) or (N, K) float16/float32 raw teacher logits
        targets: optional (B, T) or (N,) token IDs
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    s_f = student_logits.float()
    vocab_size = s_f.size(-1)
    idx = topk_indices.long().clamp(0, vocab_size - 1)
    t_vals = topk_values.detach().float()

    # Gather only the K positions from student logits (keeps memory O(B*T*K)!)
    s_gathered = s_f.gather(dim=-1, index=idx)

    # Normalize both teacher and student over the top-K support
    log_p_s = F.log_softmax(s_gathered / temperature, dim=-1)
    p_s = log_p_s.exp()
    log_p_t = F.log_softmax(t_vals / temperature, dim=-1)
    p_t = log_p_t.exp()

    per_pos_kd = _compute_divergence(log_p_s, p_s, log_p_t, p_t, mode=mode) * (temperature ** 2)

    valid_mask = None
    if targets is not None:
        valid_mask = targets != ignore_index
        valid_f = valid_mask.float()
        denom = valid_f.sum()
        if denom > 0:
            kd_loss = (per_pos_kd * valid_f).sum() / denom
        else:
            kd_loss = s_f.sum() * 0.0
    else:
        kd_loss = per_pos_kd.mean()

    if targets is not None and alpha < 1.0:
        if valid_mask is not None and valid_mask.any():
            ce_loss = F.cross_entropy(
                s_f.reshape(-1, vocab_size),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
        else:
            ce_loss = s_f.sum() * 0.0
        total_loss = alpha * kd_loss + (1.0 - alpha) * ce_loss
    else:
        ce_loss = torch.zeros((), device=student_logits.device, dtype=torch.float32)
        total_loss = kd_loss

    if not return_metrics:
        return total_loss

    with torch.no_grad():
        s_top1 = s_f.argmax(dim=-1)
        t_top1_pos = t_vals.argmax(dim=-1, keepdim=True)
        t_top1 = idx.gather(dim=-1, index=t_top1_pos).squeeze(-1)
        agree = (s_top1 == t_top1).float()
        if valid_mask is not None:
            denom = valid_mask.float().sum()
            top1_agree = float(((agree * valid_mask.float()).sum() / denom).item()) if denom > 0 else 0.0
        else:
            top1_agree = float(agree.mean().item())
        metrics = {
            "kd_loss": float(kd_loss.detach().item()),
            "ce_loss": float(ce_loss.detach().item()),
            "top1_agreement": top1_agree,
        }
    return total_loss, metrics


def hidden_distill_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    projector: torch.nn.Module | None = None,
    metric: str = "cosine",
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Align student hidden states to teacher hidden states (cosine or MSE)."""
    s_h = student_hidden.float()
    t_h = teacher_hidden.detach().float()
    if projector is not None:
        s_h = projector(s_h.to(next(projector.parameters()).dtype)).float()

    if metric == "cosine":
        per_pos = 1.0 - F.cosine_similarity(s_h, t_h, dim=-1, eps=1e-8)
    elif metric == "mse":
        per_pos = F.mse_loss(s_h, t_h, reduction="none").mean(dim=-1)
    else:
        raise ValueError(f"Unsupported hidden metric: {metric}. Expected 'cosine' or 'mse'.")

    if mask is not None:
        m = mask.float()
        denom = m.sum()
        if denom > 0:
            return (per_pos * m).sum() / denom
        return s_h.sum() * 0.0
    return per_pos.mean()
