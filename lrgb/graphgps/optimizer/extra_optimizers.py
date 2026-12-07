
"""GraphGym optimizer/scheduler registrations for modern PyG (2.5+ style)."""

import logging
import math
from dataclasses import dataclass, field
import torch.optim as optim
from torch.optim import Optimizer
from torch_geometric.graphgym.optim import SchedulerConfig
from torch_geometric.graphgym.register import register_optimizer, register_scheduler


@dataclass
class ExtendedSchedulerConfig(SchedulerConfig):
    # Override the invalid default_factory in PyG's SchedulerConfig
    steps: list = field(default_factory=lambda: [30, 60, 90])

    reduce_factor: float = 0.5
    schedule_patience: int = 15
    min_lr: float = 1e-6
    num_warmup_epochs: int = 10
    train_mode: str = "custom"
    eval_period: int = 1


@register_optimizer("adagrad")
def optimizer_adagrad(params, base_lr: float, weight_decay: float):
    return optim.Adagrad(params, lr=base_lr, weight_decay=weight_decay)


@register_optimizer("adamW")
def optimizer_adamW(params, base_lr: float, weight_decay: float):
    return optim.AdamW(params, lr=base_lr, weight_decay=weight_decay)


@register_scheduler("reduce_on_plateau")
def scheduler_reduce_on_plateau(
    optimizer: Optimizer,
    reduce_factor: float,
    schedule_patience: int,
    min_lr: float,
    train_mode: str,
    eval_period: int,
):
    if train_mode == "standard":
        raise ValueError(
            "ReduceLROnPlateau is not supported by the standard GraphGym "
            "training pipeline; use train.mode: custom."
        )
    if eval_period != 1:
        raise ValueError(
            "ReduceLROnPlateau requires train.eval_period: 1 for this "
            "implementation's patience semantics."
        )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=reduce_factor,
        patience=schedule_patience,
        min_lr=min_lr,
    )
    if not hasattr(scheduler, "get_last_lr"):
        def get_last_lr():
            return [group["lr"] for group in optimizer.param_groups]
        scheduler.get_last_lr = get_last_lr
    return scheduler


@register_scheduler("linear_with_warmup")
def scheduler_linear_with_warmup(
    optimizer: Optimizer, num_warmup_epochs: int, max_epoch: int
):
    return get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=num_warmup_epochs,
        num_training_steps=max_epoch
    )


@register_scheduler("cosine_with_warmup")
def scheduler_cosine_with_warmup(
    optimizer: Optimizer, num_warmup_epochs: int, max_epoch: int
):
    return get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=num_warmup_epochs,
        num_training_steps=max_epoch
    )


def get_linear_schedule_with_warmup(
    optimizer: Optimizer, num_warmup_steps: int, num_training_steps: int,
    last_epoch: int = -1,
):
    """Linear warmup followed by linear decay to zero (per scheduler step)."""
    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return max(1e-6, current_step / max(1, num_warmup_steps))
        return max(0.0, (num_training_steps - current_step) /
                   max(1, num_training_steps - num_warmup_steps))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)


def get_cosine_schedule_with_warmup(
    optimizer: Optimizer, num_warmup_steps: int, num_training_steps: int,
    num_cycles: float = 0.5, last_epoch: int = -1,
):
    """Linear warmup followed by cosine decay (per scheduler step)."""
    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return max(1e-6, current_step / max(1, num_warmup_steps))
        progress = (current_step - num_warmup_steps) / max(
            1, num_training_steps - num_warmup_steps
        )
        return max(0.0, 0.5 * (1.0 + math.cos(
            math.pi * num_cycles * 2.0 * progress
        )))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)
