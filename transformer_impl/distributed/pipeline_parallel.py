import torch
import torch.nn as nn


class PipelineStage(nn.Module):
    """Single contiguous partition of Transformer layers for Pipeline Parallelism."""

    def __init__(
        self,
        stage_idx: int,
        num_stages: int,
        layers: list[nn.Module],
        embedding: nn.Module | None = None,
        ln_f: nn.Module | None = None,
        output_layer: nn.Module | None = None,
    ):
        super().__init__()
        self.stage_idx = stage_idx
        self.num_stages = num_stages
        self.is_first = stage_idx == 0
        self.is_last = stage_idx == num_stages - 1
        self.embedding = embedding
        self.layers = nn.ModuleList(layers)
        self.ln_f = ln_f
        self.output_layer = output_layer

    def forward(self, x: torch.Tensor, mask=None, rotary_emb=None) -> torch.Tensor:
        if self.embedding is not None:
            x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, mask=mask, rotary_emb=rotary_emb)
        if self.ln_f is not None:
            x = self.ln_f(x)
        if self.output_layer is not None:
            x = self.output_layer(x)
        return x


def partition_model_into_stages(model: nn.Module, num_stages: int) -> list[PipelineStage]:
    """Split a Transformer model's layers into num_stages balanced PipelineStage modules."""
    layers = list(model.layers)
    n_layers = len(layers)
    num_stages = max(1, min(num_stages, n_layers))
    base = n_layers // num_stages
    rem = n_layers % num_stages

    stages = []
    start = 0
    for s in range(num_stages):
        size = base + (1 if s < rem else 0)
        end = start + size
        emb = model.embedding if s == 0 else None
        ln_f = model.ln_f if s == num_stages - 1 else None
        out = model.output_layer if s == num_stages - 1 else None
        stages.append(PipelineStage(s, num_stages, layers[start:end], embedding=emb, ln_f=ln_f, output_layer=out))
        start = end
    return stages


def run_gpipe_schedule(
    stages: list[PipelineStage],
    microbatches_x: list[torch.Tensor],
    microbatches_y: list[torch.Tensor],
    loss_fn,
    mask=None,
    rotary_emb=None,
) -> float:
    """GPipe schedule: all microbatch forwards across stages, then all backwards.

    Local multi-stage execution (mirrors exact mathematical semantics of GPipe
    across pipeline ranks without requiring a multi-GPU cluster).
    """
    num_mb = len(microbatches_x)
    stage_inputs: list[list[torch.Tensor]] = []
    stage_outputs: list[list[torch.Tensor]] = []
    losses = []

    # Forward pass for all microbatches
    for mb_idx in range(num_mb):
        x = microbatches_x[mb_idx]
        mb_inps = []
        mb_acts = []
        for s_idx, stage in enumerate(stages):
            inp = x if s_idx == 0 else mb_acts[-1].detach().requires_grad_(True)
            mb_inps.append(inp)
            out = stage(inp, mask=mask, rotary_emb=rotary_emb)
            mb_acts.append(out)
        stage_inputs.append(mb_inps)
        stage_outputs.append(mb_acts)
        logits = mb_acts[-1]
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), microbatches_y[mb_idx].reshape(-1)) / num_mb
        losses.append(loss)

    # Backward pass for all microbatches in reverse order
    total_loss = 0.0
    for mb_idx in reversed(range(num_mb)):
        loss = losses[mb_idx]
        total_loss += loss.item()
        loss.backward()
        for s_idx in reversed(range(1, len(stages))):
            grad_from_next = stage_inputs[mb_idx][s_idx].grad
            stage_outputs[mb_idx][s_idx - 1].backward(grad_from_next)
    return total_loss


def run_1f1b_schedule(
    stages: list[PipelineStage],
    microbatches_x: list[torch.Tensor],
    microbatches_y: list[torch.Tensor],
    loss_fn,
    mask=None,
    rotary_emb=None,
) -> float:
    """1F1B (One-Forward-One-Backward) interleaved schedule reducing activation memory peak.

    Executes forward immediately followed by backward as soon as a microbatch reaches
    the final stage, keeping fewer intermediate activations alive simultaneously.
    """
    num_mb = len(microbatches_x)
    total_loss = 0.0
    for mb_idx in range(num_mb):
        # Record per-stage inputs/outputs for this microbatch (interleaved F/B)
        inputs: list[torch.Tensor] = []
        outputs: list[torch.Tensor] = []
        cur = microbatches_x[mb_idx]
        for s_idx, stage in enumerate(stages):
            inp = cur if s_idx == 0 else cur.detach().requires_grad_(True)
            inputs.append(inp)
            out = stage(inp, mask=mask, rotary_emb=rotary_emb)
            outputs.append(out)
            cur = out

        loss = loss_fn(outputs[-1].reshape(-1, outputs[-1].size(-1)), microbatches_y[mb_idx].reshape(-1)) / num_mb
        total_loss += loss.item()

        # Immediate backward wave back through stages (frees activations before next microbatch)
        loss.backward()
        for s_idx in reversed(range(1, len(stages))):
            grad_from_next = inputs[s_idx].grad
            outputs[s_idx - 1].backward(grad_from_next)
    return total_loss
