"""Learning-rate scheduler factories for task modules."""

import torch


def linear_warmup_cosine_annealing_lr(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_epochs: int,
    max_epochs: int,
    start_factor: float,
    eta_min: float,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Warm up linearly before cosine-annealing for the remaining epochs."""
    if warmup_epochs == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max_epochs,
            eta_min=eta_min,
        )
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=start_factor,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max_epochs - warmup_epochs,
        eta_min=eta_min,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs],
    )


__all__ = ["linear_warmup_cosine_annealing_lr"]
