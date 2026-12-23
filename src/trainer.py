# Adapted from Lightning's Fabric trainer example (Apache-2.0).
# Copyright 2018-2021 William Falcon.
# https://github.com/Lightning-AI/pytorch-lightning/blob/master/examples/fabric/build_your_own_trainer/trainer.py
# Modified for project metrics, logging, and checkpoint handling.
# See LICENSES/Apache-2.0.txt and THIRD_PARTY_NOTICES.md.
import os
from collections.abc import Iterable, Mapping
from functools import partial
from pathlib import Path
from typing import Any, Literal, Optional, Union, cast

import torch
from lightning_utilities import apply_to_collection
from tqdm import tqdm

import lightning as L
from lightning.fabric.accelerators import Accelerator
from lightning.fabric.loggers import Logger
from lightning.fabric.strategies import Strategy
from lightning.fabric.wrappers import _unwrap_objects
from lightning.pytorch.utilities.model_helpers import is_overridden

from src.utils.metrics import Scalar, save_scalar_metrics, scalar_metrics
from src.utils.wandb import WandbRun


LRScheduler = torch.optim.lr_scheduler.LRScheduler


class MyCustomTrainer:
    def __init__(
        self,
        accelerator: Union[str, Accelerator] = "auto",
        strategy: Union[str, Strategy] = "auto",
        devices: Union[list[int], str, int] = "auto",
        precision: Union[str, int] = "32-true",
        plugins: Optional[Union[str, Any]] = None,
        callbacks: Optional[Union[list[Any], Any]] = None,
        loggers: Optional[Union[Logger, list[Logger]]] = None,
        max_epochs: Optional[int] = 1000,
        max_steps: Optional[int] = None,
        grad_accum_steps: int = 1,
        limit_train_batches: Union[int, float] = float("inf"),
        limit_val_batches: Union[int, float] = float("inf"),
        validation_frequency: int = 1,
        use_distributed_sampler: bool = True,
        checkpoint_dir: str = "./checkpoints",
        checkpoint_monitor: Optional[str] = None,
        checkpoint_mode: Literal["min", "max"] = "min",
        validation_metrics_path: Optional[Union[str, Path]] = None,
        wandb: Optional[WandbRun] = None,
    ) -> None:
        """Exemplary Trainer with Fabric. This is a very simple trainer focused on readability but with reduced
        featureset. As a trainer with more included features, we recommend using the
        :class:`lightning.pytorch.Trainer`.

        Args:
            accelerator: The hardware to run on. Possible choices are:
                ``"cpu"``, ``"cuda"``, ``"mps"``, ``"gpu"``, ``"tpu"``, ``"auto"``.
            strategy: Strategy for how to run across multiple devices. Possible choices are:
                ``"dp"``, ``"ddp"``, ``"ddp_spawn"``, ``"deepspeed"``, ``"fsdp"``.
            devices: Number of devices to train on (``int``),
                which GPUs to train on (``list`` or ``str``), or ``"auto"``.
                The value applies per node.
            precision: Double precision (``"64"``), full precision (``"32"``), half precision AMP (``"16-mixed"``),
                or bfloat16 precision AMP (``"bf16-mixed"``).
            plugins: One or several custom plugins
            callbacks: A single callback or a list of callbacks. The following hooks are supported:
                - on_train_epoch_start
                - on train_epoch_end
                - on_train_batch_start
                - on_train_batch_end
                - on_before_backward
                - on_after_backward
                - on_before_zero_grad
                - on_before_optimizer_step
                - on_validation_model_eval
                - on_validation_model_train
                - on_validation_epoch_start
                - on_validation_epoch_end
                - on_validation_batch_start
                - on_validation_batch_end

            loggers: A single logger or a list of loggers. See :meth:`~lightning.fabric.fabric.Fabric.log` for more
                information.
            max_epochs: The maximum number of epochs to train
            max_steps: The maximum number of (optimizer) steps to train
            grad_accum_steps: How many batches to process before each optimizer step
            limit_train_batches: Limits the number of train batches per epoch
                If greater than number of batches in the dataloader, this has no effect.
            limit_val_batches: Limits the number of validation batches per epoch.
                If greater than number of batches in the dataloader, this has no effect.
            validation_frequency: How many epochs to run before each validation epoch.
            use_distributed_sampler: Wraps the sampler of each dataloader with a respective distributed-aware sampler
                in case of distributed training.
            checkpoint_dir: Directory to store checkpoints to.
            checkpoint_monitor: Validation epoch metric used to select ``best.ckpt``.
            checkpoint_mode: Whether a lower or higher monitored value is better.
            validation_metrics_path: Optional JSON path for the best validation metrics.
            wandb: Optional initialized W&B run (or compatible object) used for
                scalar train and validation logging.

        Warning:
            callbacks written for the lightning trainer (especially making assumptions on the trainer), won't work!

        """

        self.fabric = L.Fabric(
            accelerator=accelerator,
            strategy=strategy,
            devices=devices,
            precision=precision,
            plugins=plugins,
            callbacks=callbacks,
            loggers=loggers,
        )
        self.global_step = 0
        self.wandb = wandb
        self.grad_accum_steps: int = grad_accum_steps
        self.current_epoch = 0

        self.max_epochs = max_epochs
        self.max_steps = max_steps
        self.should_stop = False

        # ensures limit_X_batches is either int or inf
        if not isinstance(limit_train_batches, int):
            assert limit_train_batches == float("inf")

        if not isinstance(limit_val_batches, int):
            assert limit_val_batches == float("inf")

        self.limit_train_batches = limit_train_batches
        self.limit_val_batches = limit_val_batches
        self.validation_frequency = validation_frequency
        self.use_distributed_sampler = use_distributed_sampler
        self._current_train_return: Union[torch.Tensor, Mapping[str, Any]] = {}
        self._current_val_return: Optional[Union[torch.Tensor, Mapping[str, Any]]] = {}
        self._current_test_return: Optional[Union[torch.Tensor, Mapping[str, Any]]] = {}

        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_monitor = checkpoint_monitor
        self.checkpoint_mode = checkpoint_mode
        self.validation_metrics_path = (
            Path(validation_metrics_path)
            if validation_metrics_path is not None
            else None
        )
        self.best_metric: Optional[float] = None
        self.best_validation_metrics: Optional[dict[str, Scalar]] = None

    def fit(
        self,
        model: L.LightningModule,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
    ) -> Optional[dict[str, Scalar]]:
        """The main entrypoint of the trainer, triggering the actual training.

        Args:
            model: the LightningModule to train.
                Can have the same hooks as :attr:`callbacks` (see :meth:`MyCustomTrainer.__init__`).
            train_loader: the training dataloader. Has to be an iterable returning batches.
            val_loader: the validation dataloader. Has to be an iterable returning batches.
                If not specified, no validation will run.

        """
        self.global_step = 0
        self.current_epoch = 0
        self.best_metric = None
        self.best_validation_metrics = None
        self.should_stop = False
        self.fabric.launch()

        # setup dataloaders
        train_loader = self.fabric.setup_dataloaders(train_loader, use_distributed_sampler=self.use_distributed_sampler)
        if val_loader is not None:
            val_loader = self.fabric.setup_dataloaders(val_loader, use_distributed_sampler=self.use_distributed_sampler)

        # setup model and optimizer
        if isinstance(self.fabric.strategy, L.fabric.strategies.fsdp.FSDPStrategy):
            # currently, there is no way to support fsdp with model.configure_optimizers in fabric
            # as it would require fabric to hold a reference to the model, which we don't want to.
            raise NotImplementedError("BYOT currently does not support FSDP")

        optimizer, scheduler_cfg = self._parse_optimizers_schedulers(
            model.configure_optimizers()
        )
        assert optimizer is not None
        model, optimizer = self.fabric.setup(model, optimizer)

        while not self.should_stop:
            self.train_loop(
                model,
                optimizer,
                train_loader,
                limit_batches=self.limit_train_batches,
                scheduler_cfg=scheduler_cfg,
            )

            validation_metrics = None
            if self.should_validate:
                validation_metrics = self.val_loop(
                    model,
                    val_loader,
                    limit_batches=self.limit_val_batches,
                )

            self.step_scheduler(model, scheduler_cfg, level="epoch", current_value=self.current_epoch)

            self.current_epoch += 1

            # stopping condition on epoch level
            if self.max_epochs is not None and self.current_epoch >= self.max_epochs:
                self.should_stop = True

            if validation_metrics is not None:
                self.save_best_if_improved(model, validation_metrics)
        return self.best_validation_metrics

    def test(
        self,
        model: L.LightningModule,
        test_loader: torch.utils.data.DataLoader,
        ckpt_path: str,
    ) -> Union[torch.Tensor, Mapping[str, Any]]:
        """Load a selected checkpoint and evaluate one test dataloader."""
        self.fabric.launch()
        test_loader = self.fabric.setup_dataloaders(
            test_loader,
            use_distributed_sampler=self.use_distributed_sampler,
        )
        model = self.fabric.setup(model)
        self.fabric.load(ckpt_path, {"model": model})

        model.eval()
        epoch_outputs: list[Union[torch.Tensor, Mapping[str, Any]]] = []
        iterable = self.progbar_wrapper(
            test_loader,
            total=len(test_loader),
            desc="Test",
        )
        with torch.no_grad():
            for batch_idx, batch in enumerate(iterable):
                out = model.test_step(batch, batch_idx)
                out = apply_to_collection(out, torch.Tensor, lambda value: value.detach())
                epoch_outputs.extend(self._gather_evaluation_output(out))
                self._format_iterable(iterable, out, "test")
        self._current_test_return = self._reduce_epoch_outputs(model, epoch_outputs)
        self._log_wandb(self._current_test_return, "test")
        return self._current_test_return

    def train_loop(
        self,
        model: L.LightningModule,
        optimizer: torch.optim.Optimizer,
        train_loader: torch.utils.data.DataLoader,
        limit_batches: Union[int, float] = float("inf"),
        scheduler_cfg: Optional[Mapping[str, Any]] = None,
    ):
        """The training loop running a single training epoch.

        Args:
            model: the LightningModule to train
            optimizer: the optimizer, optimizing the LightningModule.
            train_loader: The dataloader yielding the training batches.
            limit_batches: Limits the batches during this training epoch.
                If greater than the number of batches in the ``train_loader``, this has no effect.
            scheduler_cfg: The learning rate scheduler configuration.
                Have a look at :meth:`~lightning.pytorch.core.LightningModule.configure_optimizers`
                for supported values.

        """
        self.fabric.call("on_train_epoch_start")
        epoch_outputs: list[Union[torch.Tensor, Mapping[str, Any]]] = []
        iterable = self.progbar_wrapper(
            train_loader, total=min(len(train_loader), limit_batches), desc=f"Epoch {self.current_epoch}"
        )

        for batch_idx, batch in enumerate(iterable):
            # end epoch if stopping training completely or max batches for this epoch reached
            if self.should_stop or batch_idx >= limit_batches:
                break

            self.fabric.call("on_train_batch_start", batch, batch_idx)

            # check if optimizer should step in gradient accumulation
            should_optim_step = self.global_step % self.grad_accum_steps == 0
            if should_optim_step:
                # currently only supports a single optimizer
                self.fabric.call("on_before_optimizer_step", optimizer)

                # optimizer step runs train step internally through closure
                optimizer.step(partial(self.training_step, model=model, batch=batch, batch_idx=batch_idx))
                self.fabric.call("on_before_zero_grad", optimizer)

                optimizer.zero_grad()

            else:
                # gradient accumulation -> no optimizer step
                self.training_step(model=model, batch=batch, batch_idx=batch_idx)

            self.fabric.call("on_train_batch_end", self._current_train_return, batch, batch_idx)
            epoch_outputs.append(self._current_train_return)

            # this guard ensures, we only step the scheduler once per global step
            if should_optim_step:
                self.step_scheduler(model, scheduler_cfg, level="step", current_value=self.global_step)

            # add output values to progress bar
            self._format_iterable(iterable, self._current_train_return, "train")

            # only increase global step if optimizer stepped
            self.global_step += int(should_optim_step)
            self._log_wandb(self._current_train_return, "train")

            # stopping criterion on step level
            if self.max_steps is not None and self.global_step >= self.max_steps:
                self.should_stop = True
                break

        self._current_train_return = self._reduce_epoch_outputs(model, epoch_outputs)
        if getattr(_unwrap_objects(model), "reduce_epoch_outputs", None) is not None:
            self._log_wandb(self._current_train_return, "train_epoch")
        self.fabric.call("on_train_epoch_end")

    def val_loop(
        self,
        model: L.LightningModule,
        val_loader: Optional[torch.utils.data.DataLoader],
        limit_batches: Union[int, float] = float("inf"),
    ) -> Optional[Union[torch.Tensor, Mapping[str, Any]]]:
        """The validation loop running a single validation epoch.

        Args:
            model: the LightningModule to evaluate
            val_loader: The dataloader yielding the validation batches.
            limit_batches: Limits the batches during this validation epoch.
                If greater than the number of batches in the ``val_loader``, this has no effect.

        """
        # no validation if val_loader wasn't passed
        if val_loader is None:
            return None

        # no validation but warning if val_loader was passed, but validation_step not implemented
        if val_loader is not None and not is_overridden("validation_step", _unwrap_objects(model)):
            L.fabric.utilities.rank_zero_warn(
                "Your LightningModule does not have a validation_step implemented, "
                "but you passed a validation dataloder. Skipping Validation."
            )
            return None

        if not is_overridden("on_validation_model_eval", _unwrap_objects(model)):
            model.eval()
        else:
            self.fabric.call("on_validation_model_eval")  # calls `model.eval()`

        torch.set_grad_enabled(False)

        self.fabric.call("on_validation_epoch_start")
        epoch_outputs: list[Union[torch.Tensor, Mapping[str, Any]]] = []

        iterable = self.progbar_wrapper(val_loader, total=min(len(val_loader), limit_batches), desc="Validation")

        for batch_idx, batch in enumerate(iterable):
            # end epoch if stopping training completely or max batches for this epoch reached
            if batch_idx >= limit_batches:
                break

            self.fabric.call("on_validation_batch_start", batch, batch_idx)

            out = model.validation_step(batch, batch_idx)
            # avoid gradients in stored/accumulated values -> prevents potential OOM
            out = apply_to_collection(out, torch.Tensor, lambda x: x.detach())

            self.fabric.call("on_validation_batch_end", out, batch, batch_idx)
            self._current_val_return = out
            epoch_outputs.extend(self._gather_evaluation_output(out))

            self._format_iterable(iterable, self._current_val_return, "val")
            self._log_wandb(self._current_val_return, "val")

        self._current_val_return = self._reduce_epoch_outputs(model, epoch_outputs)
        if getattr(_unwrap_objects(model), "reduce_epoch_outputs", None) is not None:
            self._log_wandb(self._current_val_return, "val_epoch")

        self.fabric.call("on_validation_epoch_end")

        if not is_overridden("on_validation_model_train", _unwrap_objects(model)):
            model.train()
        else:
            self.fabric.call("on_validation_model_train")
        torch.set_grad_enabled(True)
        return self._current_val_return

    def _gather_evaluation_output(
        self,
        output: Union[torch.Tensor, Mapping[str, Any]],
    ) -> list[Union[torch.Tensor, Mapping[str, Any]]]:
        """Gather one evaluation output so every rank reduces global metrics."""
        if self.fabric.world_size == 1:
            return [output]
        gathered = self.fabric.all_gather(output)
        return [
            apply_to_collection(
                gathered,
                torch.Tensor,
                lambda value: value[rank],
            )
            for rank in range(self.fabric.world_size)
        ]

    def training_step(self, model: L.LightningModule, batch: Any, batch_idx: int) -> torch.Tensor:
        """A single training step, running forward and backward. The optimizer step is called separately, as this is
        given as a closure to the optimizer step.

        Args:
            model: the lightning module to train
            batch: the batch to run the forward on
            batch_idx: index of the current batch w.r.t the current epoch

        """
        outputs: Union[torch.Tensor, Mapping[str, Any]] = model.training_step(batch, batch_idx=batch_idx)

        loss = outputs if isinstance(outputs, torch.Tensor) else outputs["loss"]

        self.fabric.call("on_before_backward", loss)
        self.fabric.backward(loss)
        self.fabric.call("on_after_backward")

        # avoid gradients in stored/accumulated values -> prevents potential OOM
        self._current_train_return = apply_to_collection(outputs, dtype=torch.Tensor, function=lambda x: x.detach())

        return loss

    @staticmethod
    def _reduce_epoch_outputs(
        model: L.LightningModule,
        outputs: list[Union[torch.Tensor, Mapping[str, Any]]],
    ) -> Union[torch.Tensor, Mapping[str, Any]]:
        """Reduce detached step outputs, delegating task-specific metrics to the model."""
        if not outputs:
            return {}
        unwrapped_model = _unwrap_objects(model)
        reducer = getattr(unwrapped_model, "reduce_epoch_outputs", None)
        if reducer is not None and all(isinstance(output, Mapping) for output in outputs):
            return reducer(outputs)
        if all(isinstance(output, torch.Tensor) for output in outputs):
            return torch.stack(cast(list[torch.Tensor], outputs)).mean()

        mapping_outputs = cast(list[Mapping[str, Any]], outputs)
        reduced: dict[str, Any] = {}
        for name in mapping_outputs[0]:
            if name.startswith("_"):
                continue
            values = [output[name] for output in mapping_outputs]
            if all(isinstance(value, torch.Tensor) for value in values):
                reduced[name] = torch.stack(cast(list[torch.Tensor], values)).mean()
            else:
                reduced[name] = sum(values) / len(values)
        return reduced

    def step_scheduler(
        self,
        model: L.LightningModule,
        scheduler_cfg: Optional[Mapping[str, Any]],
        level: Literal["step", "epoch"],
        current_value: int,
    ) -> None:
        """Steps the learning rate scheduler if necessary.

        Args:
            model: The LightningModule to train
            scheduler_cfg: The learning rate scheduler configuration.
                Have a look at :meth:`lightning.pytorch.LightningModule.configure_optimizers` for supported values.
            level: whether we are trying to step on epoch- or step-level
            current_value: Holds the current_epoch if ``level==epoch``, else holds the ``global_step``

        """

        # no scheduler
        if scheduler_cfg is None:
            return

        # wrong interval (step vs. epoch)
        if scheduler_cfg["interval"] != level:
            return

        # right interval, but wrong step wrt frequency
        if (current_value + 1) % cast(int, scheduler_cfg["frequency"]) != 0:
            return

        # assemble potential monitored values
        possible_monitor_vals = {None: None}
        if isinstance(self._current_train_return, torch.Tensor):
            possible_monitor_vals["train_loss"] = self._current_train_return
        elif isinstance(self._current_train_return, Mapping):
            possible_monitor_vals.update({"train_" + k: v for k, v in self._current_train_return.items()})

        if isinstance(self._current_val_return, torch.Tensor):
            possible_monitor_vals["val_loss"] = self._current_val_return
        elif isinstance(self._current_val_return, Mapping):
            possible_monitor_vals.update({"val_" + k: v for k, v in self._current_val_return.items()})

        try:
            monitor = possible_monitor_vals[cast(Optional[str], scheduler_cfg["monitor"])]
        except KeyError as ex:
            possible_keys = list(possible_monitor_vals.keys())
            raise KeyError(
                f"monitor {scheduler_cfg['monitor']} is invalid. Possible values are {possible_keys}."
            ) from ex

        # rely on model hook for actual step
        model.lr_scheduler_step(scheduler_cfg["scheduler"], monitor)

    @property
    def should_validate(self) -> bool:
        """Whether to currently run validation."""
        return self.current_epoch % self.validation_frequency == 0

    def progbar_wrapper(self, iterable: Iterable, total: int, **kwargs: Any):
        """Wraps the iterable with tqdm for global rank zero.

        Args:
            iterable: the iterable to wrap with tqdm
            total: the total length of the iterable, necessary in case the number of batches was limited.

        """
        if self.fabric.is_global_zero:
            return tqdm(iterable, total=total, **kwargs)
        return iterable

    def save_best_if_improved(
        self,
        model: L.LightningModule,
        validation_metrics: Union[torch.Tensor, Mapping[str, Any]],
    ) -> bool:
        """Save ``best.ckpt`` when the configured validation monitor improves."""
        if self.checkpoint_monitor is None:
            return False
        if not isinstance(validation_metrics, Mapping):
            available = ["loss"]
            metric_value = validation_metrics if self.checkpoint_monitor == "loss" else None
        else:
            available = list(validation_metrics)
            monitor = self.checkpoint_monitor.removeprefix("val/")
            metric_value = validation_metrics.get(monitor)
        if metric_value is None:
            raise KeyError(
                f"checkpoint monitor {self.checkpoint_monitor!r} is unavailable; "
                f"choose from {available}"
            )
        value = float(metric_value.item() if isinstance(metric_value, torch.Tensor) else metric_value)
        improved = self.best_metric is None
        if self.best_metric is not None:
            improved = (
                value < self.best_metric
                if self.checkpoint_mode == "min"
                else value > self.best_metric
            )
        if not improved:
            return False
        self.best_metric = value
        metrics = (
            validation_metrics
            if isinstance(validation_metrics, Mapping)
            else {"loss": validation_metrics}
        )
        self.best_validation_metrics = scalar_metrics(metrics)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.fabric.save(
            os.path.join(self.checkpoint_dir, "best.ckpt"),
            {"model": model},
        )
        if self.validation_metrics_path is not None and self.fabric.is_global_zero:
            save_scalar_metrics(
                {
                    **self.best_validation_metrics,
                    "epoch": self.current_epoch,
                },
                self.validation_metrics_path,
            )
        return True

    def _parse_optimizers_schedulers(
        self, configure_optim_output
    ) -> tuple[
        Optional[L.fabric.utilities.types.Optimizable],
        Optional[Mapping[str, Any]],
    ]:
        """Parse one optimizer and an optional learning-rate scheduler.

        Args:
            configure_optim_output: The output of ``configure_optimizers``.
                For supported values, please refer to :meth:`lightning.pytorch.LightningModule.configure_optimizers`.

        """
        lr_defaults = {"interval": "epoch", "frequency": 1, "monitor": "val_loss"}

        if configure_optim_output is None:
            return None, None

        if isinstance(configure_optim_output, L.fabric.utilities.types.Optimizable):
            return configure_optim_output, None

        if isinstance(configure_optim_output, LRScheduler):
            return None, {**lr_defaults, "scheduler": configure_optim_output}

        if isinstance(configure_optim_output, Mapping):
            if "scheduler" not in configure_optim_output:
                raise ValueError("scheduler config must contain 'scheduler'")
            return None, {**lr_defaults, **configure_optim_output}

        if isinstance(configure_optim_output, (list, tuple)):
            optimizer = None
            lr_scheduler_cfg = None
            for candidate in configure_optim_output:
                parsed_optimizer, parsed_lr = self._parse_optimizers_schedulers(
                    candidate
                )
                if parsed_optimizer is not None:
                    if optimizer is not None:
                        raise NotImplementedError("BYOT only supports a single optimizer")
                    optimizer = parsed_optimizer
                if parsed_lr is not None:
                    if lr_scheduler_cfg is not None:
                        raise ValueError("only one LR scheduler is supported")
                    lr_scheduler_cfg = parsed_lr
            return optimizer, lr_scheduler_cfg

        raise TypeError(
            "configure_optimizers must return an optimizer, scheduler config, "
            "or a tuple/list containing them"
        )

    def _log_wandb(
        self,
        candidates: Optional[
            Union[torch.Tensor, Mapping[str, Union[torch.Tensor, float, int]]]
        ],
        prefix: str,
    ) -> None:
        """Log scalar step outputs on global rank zero when W&B is configured."""
        if self.wandb is None or candidates is None or not self.fabric.is_global_zero:
            return

        if isinstance(candidates, Mapping):
            candidates = {k: v for k, v in candidates.items() if not k.startswith("_")}
        values = apply_to_collection(candidates, torch.Tensor, lambda value: value.item())
        metrics: dict[str, Any] = {
            "trainer/global_step": self.global_step,
            "trainer/epoch": self.current_epoch,
        }
        if isinstance(candidates, torch.Tensor):
            metrics[f"{prefix}/loss"] = values
        else:
            metrics.update(
                {
                    f"{prefix}/{name}": value
                    for name, value in values.items()
                }
            )
        self.wandb.log(metrics, step=self.global_step)

    @staticmethod
    def _format_iterable(
        prog_bar, candidates: Optional[Union[torch.Tensor, Mapping[str, Union[torch.Tensor, float, int]]]], prefix: str
    ):
        """Adds values as postfix string to progressbar.

        Args:
            prog_bar: a progressbar (on global rank zero) or an iterable (every other rank).
            candidates: the values to add as postfix strings to the progressbar.
            prefix: the prefix to add to each of these values.

        """
        if isinstance(prog_bar, tqdm) and candidates is not None:
            postfix_str = ""
            if isinstance(candidates, Mapping):
                candidates = {k: v for k, v in candidates.items() if not k.startswith("_")}
            float_candidates = apply_to_collection(candidates, torch.Tensor, lambda x: x.item())
            if isinstance(candidates, torch.Tensor):
                postfix_str += f" {prefix}_loss: {float_candidates:.3f}"
            elif isinstance(candidates, Mapping):
                for k, v in float_candidates.items():
                    postfix_str += f" {prefix}_{k}: {v:.3f}"

            if postfix_str:
                prog_bar.set_postfix_str(postfix_str)
