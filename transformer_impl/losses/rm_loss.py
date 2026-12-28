import torch
import torch.nn.functional as F


def bradley_terry_loss(
    r_chosen: torch.Tensor,
    r_rejected: torch.Tensor,
    margin: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Pairwise Bradley-Terry preference loss for Reward Model training.

    L = -E[log sigmoid(r_chosen - r_rejected - margin)]
    """
    diff = r_chosen - r_rejected - margin
    loss = -F.logsigmoid(diff).mean()
    with torch.no_grad():
        raw_diff = r_chosen - r_rejected
        acc = (raw_diff > 0).float().mean().item()
        mean_margin = raw_diff.mean().item()
    return loss, {"accuracy": acc, "reward_margin": mean_margin}
