"""Lightning task adapter for reference-conditioned tactile models."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Literal

import lightning as L
import torch
from timm.optim import param_groups_weight_decay
from torch import nn

OptimizerFactory = Callable[
    [Iterable[nn.Parameter] | Iterable[dict[str, Any]]],
    torch.optim.Optimizer,
]
LearningRateSchedulerFactory = Callable[
    [torch.optim.Optimizer],
    torch.optim.lr_scheduler.LRScheduler,
]


def _macro_f1_from_counts(
    true_positive_counts: torch.Tensor,
    predicted_counts: torch.Tensor,
    target_counts: torch.Tensor,
) -> torch.Tensor:
    """Compute macro F1 over classes present in targets or predictions."""
    denominators = predicted_counts + target_counts
    present = denominators > 0
    return (
        2 * true_positive_counts[present].to(dtype=torch.float32)
        / denominators[present]
    ).mean()


def pruning_metrics_from_patch_mask(
    patch_mask: torch.Tensor,
    *,
    padded_patch_token_count: int,
) -> dict[str, torch.Tensor]:
    """Compute batch pruning metrics from the scorer's original patch mask."""
    keep_counts = patch_mask.to(dtype=torch.float32).sum(dim=-1)
    patch_count = patch_mask.shape[-1]
    batch_size = patch_mask.shape[0]
    fully_pruned_count = (
        (keep_counts == 0).reshape(batch_size, -1).all(dim=1).sum()
    )
    return {
        "true_pruned_tokens": patch_count - keep_counts.mean(),
        "effective_pruned_tokens": patch_mask.new_tensor(
            patch_count - padded_patch_token_count,
            dtype=torch.float32,
        ),
        "fully_pruned_count": fully_pruned_count,
        "fully_pruned_ratio": fully_pruned_count.to(dtype=torch.float32)
        / batch_size,
    }


class ReferenceConditionedTask(L.LightningModule):
    """Adapt a reference-conditioned model to task loss and optimization hooks."""

    def __init__(
        self,
        model: nn.Module,
        *,
        criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        optimizer_factory: OptimizerFactory,
        optimizer_weight_decay: float | None = None,
        learning_rate_scheduler_factory: LearningRateSchedulerFactory | None = None,
        learning_rate_scheduler_interval: Literal["step", "epoch"] = "epoch",
        learning_rate_scheduler_frequency: int = 1,
        learning_rate_scheduler_monitor: str | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.criterion = criterion
        self.optimizer_factory = optimizer_factory
        self.optimizer_weight_decay = optimizer_weight_decay
        self.learning_rate_scheduler_factory = learning_rate_scheduler_factory
        self.learning_rate_scheduler_interval = learning_rate_scheduler_interval
        self.learning_rate_scheduler_frequency = learning_rate_scheduler_frequency
        self.learning_rate_scheduler_monitor = learning_rate_scheduler_monitor

    def forward(
        self,
        sample: torch.Tensor,
        *,
        reference: torch.Tensor,
        scoring_sample: torch.Tensor | None = None, # this becomes None if the scoring sample does not exist. This is the case for all datasets except force_faf
    ) -> torch.Tensor:
        if scoring_sample is not None:
            return self.model(
                sample,
                reference=reference,
                scoring_sample=scoring_sample,
            )
        return self.model(sample, reference=reference)

    def _step(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        prediction = self(
            batch["sample"],
            reference=batch["reference"],
            scoring_sample=batch.get("scoring_sample"),
        )
        return self.criterion(prediction, batch["label"])

    def training_step(
        self,
        batch: Mapping[str, torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        del batch_idx
        return self._step(batch)

    def validation_step(
        self,
        batch: Mapping[str, torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        del batch_idx
        return self._step(batch)

    def configure_optimizers(
        self,
    ) -> torch.optim.Optimizer | tuple[torch.optim.Optimizer, Mapping[str, Any]]:
        parameters: Iterable[nn.Parameter] | Iterable[dict[str, Any]]
        if self.optimizer_weight_decay is None:
            parameters = self.parameters()
        else:
            parameters = param_groups_weight_decay(
                self.model,
                weight_decay=self.optimizer_weight_decay,
                no_weight_decay_list=self.model.no_weight_decay(),
            )
        optimizer = self.optimizer_factory(parameters)
        if self.learning_rate_scheduler_factory is None:
            return optimizer
        return optimizer, {
            "scheduler": self.learning_rate_scheduler_factory(optimizer),
            "interval": self.learning_rate_scheduler_interval,
            "frequency": self.learning_rate_scheduler_frequency,
            "monitor": self.learning_rate_scheduler_monitor,
        }


class SitrTask(ReferenceConditionedTask):
    """Task-aware SITR adapter with sample-weighted epoch and pruning metrics."""

    def __init__(
        self,
        model: nn.Module,
        *,
        task_type: Literal["classification", "pose", "force"],
        criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        optimizer_factory: OptimizerFactory,
        optimizer_weight_decay: float | None = None,
        learning_rate_scheduler_factory: LearningRateSchedulerFactory | None = None,
        learning_rate_scheduler_interval: Literal["step", "epoch"] = "epoch",
        learning_rate_scheduler_frequency: int = 1,
        learning_rate_scheduler_monitor: str | None = None,
        macro_f1: bool = False,
    ) -> None:
        super().__init__(
            model,
            criterion=criterion,
            optimizer_factory=optimizer_factory,
            optimizer_weight_decay=optimizer_weight_decay,
            learning_rate_scheduler_factory=learning_rate_scheduler_factory,
            learning_rate_scheduler_interval=learning_rate_scheduler_interval,
            learning_rate_scheduler_frequency=learning_rate_scheduler_frequency,
            learning_rate_scheduler_monitor=learning_rate_scheduler_monitor,
        )
        self.task_type = task_type
        self.macro_f1 = macro_f1

    def _step(self, batch: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
        prediction = self(
            batch["sample"],
            reference=batch["reference"],
            scoring_sample=batch.get("scoring_sample"),
        )
        target = batch["label"]
        loss = self.criterion(prediction, target)
        batch_size = target.shape[0]
        batch_size_tensor = loss.new_tensor(batch_size)

        patch_mask = self.model._tactile_pruning_info["patch_mask"]
        token_mask = self.model._tactile_pruning_info["token_mask"]
        pruning_metrics = pruning_metrics_from_patch_mask(
            patch_mask,
            padded_patch_token_count=(
                token_mask.shape[-1] - self.model.num_prefix_tokens
            ),
        )
        output: dict[str, torch.Tensor] = {
            "loss": loss,
            **{name: value.detach() for name, value in pruning_metrics.items()},
            "_batch_size": batch_size_tensor,
            "_loss_sum": loss.detach() * batch_size,
        }
        if self.task_type == "classification":
            predicted_label = prediction.argmax(dim=1)
            correct_count = (predicted_label == target).sum()
            output["accuracy"] = correct_count.to(dtype=torch.float32) / batch_size
            output["_correct_count"] = correct_count.detach()
            if self.macro_f1:
                class_count = prediction.shape[1]
                true_positive_counts = torch.bincount(
                    target[predicted_label == target],
                    minlength=class_count,
                )
                predicted_counts = torch.bincount(
                    predicted_label,
                    minlength=class_count,
                )
                target_counts = torch.bincount(target, minlength=class_count)
                output["macro_f1"] = _macro_f1_from_counts(
                    true_positive_counts,
                    predicted_counts,
                    target_counts,
                )
                output["_true_positive_counts"] = true_positive_counts.detach()
                output["_predicted_counts"] = predicted_counts.detach()
                output["_target_counts"] = target_counts.detach()
        else:
            error = prediction - target
            squared_error = error.square()
            mse = squared_error.mean()
            output["mse"] = mse.detach()
            output["rmse"] = mse.detach().sqrt()
            output["_squared_error_sum"] = squared_error.detach().sum()
            output["_target_count"] = loss.new_tensor(target.numel())
            if self.task_type == "force":
                output["_absolute_error_sum"] = error.abs().detach().sum()
                output["_target_absolute_sum"] = target.abs().detach().sum()
        return output

    def training_step(
        self,
        batch: Mapping[str, torch.Tensor],
        batch_idx: int,
    ) -> Mapping[str, torch.Tensor]:
        del batch_idx
        return self._step(batch)

    def validation_step(
        self,
        batch: Mapping[str, torch.Tensor],
        batch_idx: int,
    ) -> Mapping[str, torch.Tensor]:
        del batch_idx
        return self._step(batch)

    def test_step(
        self,
        batch: Mapping[str, torch.Tensor],
        batch_idx: int,
    ) -> Mapping[str, torch.Tensor]:
        del batch_idx
        return self._step(batch)

    def reduce_epoch_outputs(
        self,
        outputs: Sequence[Mapping[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        """Reduce scalar batch sufficient statistics into epoch metrics."""
        sample_count = torch.stack([output["_batch_size"] for output in outputs]).sum()
        metrics = {
            "loss": torch.stack([output["_loss_sum"] for output in outputs]).sum()
            / sample_count,
            "true_pruned_tokens": sum(
                output["true_pruned_tokens"] * output["_batch_size"]
                for output in outputs
            )
            / sample_count,
            "effective_pruned_tokens": sum(
                output["effective_pruned_tokens"] * output["_batch_size"]
                for output in outputs
            )
            / sample_count,
            "fully_pruned_count": torch.stack(
                [output["fully_pruned_count"] for output in outputs]
            ).sum(),
        }
        metrics["fully_pruned_ratio"] = (
            metrics["fully_pruned_count"].to(dtype=torch.float32) / sample_count
        )
        if self.task_type == "classification":
            metrics["accuracy"] = torch.stack(
                [output["_correct_count"] for output in outputs]
            ).sum() / sample_count
            if self.macro_f1:
                true_positive_counts = torch.stack(
                    [output["_true_positive_counts"] for output in outputs]
                ).sum(dim=0)
                predicted_counts = torch.stack(
                    [output["_predicted_counts"] for output in outputs]
                ).sum(dim=0)
                target_counts = torch.stack(
                    [output["_target_counts"] for output in outputs]
                ).sum(dim=0)
                metrics["macro_f1"] = _macro_f1_from_counts(
                    true_positive_counts,
                    predicted_counts,
                    target_counts,
                )
        else:
            squared_error_sum = torch.stack(
                [output["_squared_error_sum"] for output in outputs]
            ).sum()
            target_count = torch.stack(
                [output["_target_count"] for output in outputs]
            ).sum()
            metrics["mse"] = squared_error_sum / target_count
            metrics["rmse"] = metrics["mse"].sqrt()
            if self.task_type == "force":
                absolute_error_sum = torch.stack(
                    [output["_absolute_error_sum"] for output in outputs]
                ).sum()
                target_absolute_sum = torch.stack(
                    [output["_target_absolute_sum"] for output in outputs]
                ).sum()
                metrics["relative_l1_error_percent"] = (
                    100 * absolute_error_sum / target_absolute_sum
                )
        return metrics


__all__ = [
    "LearningRateSchedulerFactory",
    "OptimizerFactory",
    "ReferenceConditionedTask",
    "SitrTask",
    "pruning_metrics_from_patch_mask",
]
