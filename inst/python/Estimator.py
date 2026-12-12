# Copyright 2022-2026 Observational Health Data Sciences and Informatics
# SPDX-License-Identifier: Apache-2.0

import contextlib
import copy
from dataclasses import dataclass, fields
import inspect
import math
import os
import random
import time
from typing import Any
import warnings

import torch
from torch.utils.data import DataLoader, BatchSampler, RandomSampler, SequentialSampler
from tqdm import tqdm

from BaseModel import BaseModel
from InitStrategy import create_init_strategy
from Predictor import batch_to_device, predict_proba as run_predict_proba, save_model
from schedules import get_schedule
try:
    import numpy as np
except ImportError:
    np = None


@dataclass
class EstimatorConfig:
    """Validated training settings for ``Estimator``."""

    device: Any = "cpu"
    optimizer: Any = torch.optim.AdamW
    criterion: Any = torch.nn.BCEWithLogitsLoss
    learning_rate: float | str = 3e-4
    weight_decay: float = 1e-5
    batch_size: int = 1024
    epochs: int = 5
    scheduler: dict | None = None
    early_stopping: dict | None = None
    compile: bool = False
    find_lr: bool = False
    metric: Any = None
    accumulation_steps: int | None = None
    seed: int = 0
    init_output_bias: bool = False
    grad_clip_norm: float | None = None
    deterministic: bool = False
    holdout_fraction: float = 0.1
    verbose: bool = True
    init_strategy: Any = None
    finetune_model_path: str | None = None
    temporal_settings: dict | None = None

    @classmethod
    def from_dict(cls, raw: dict) -> "EstimatorConfig":
        data = dict(raw)
        # Accept legacy key produced by the old camelCase regex
        if "find_l_r" in data:
            legacy_find_lr = data.pop("find_l_r")
            data.setdefault("find_lr", legacy_find_lr)
        # R's setEstimator() attaches paramsToTune for hyperparameter expansion
        data.pop("params_to_tune", None)

        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"Unknown estimator setting(s): {', '.join(unknown)}"
            )

        cfg = cls(**data)
        cfg.seed = 0 if cfg.seed is None else int(cfg.seed)
        cfg.device = cfg.device() if callable(cfg.device) else cfg.device
        cfg.deterministic = bool(cfg.deterministic)
        cfg.verbose = bool(cfg.verbose)
        cfg.epochs = int(cfg.epochs)
        cfg.find_lr = bool(cfg.find_lr)
        cfg.learning_rate = 3e-4 if cfg.find_lr else float(cfg.learning_rate)
        cfg.weight_decay = float(cfg.weight_decay)
        cfg.batch_size = int(cfg.batch_size)
        cfg.init_output_bias = bool(cfg.init_output_bias)
        cfg.compile = bool(cfg.compile)
        cfg.grad_clip_norm = (
            None if cfg.grad_clip_norm is None else float(cfg.grad_clip_norm)
        )
        if callable(cfg.accumulation_steps):
            cfg.accumulation_steps = cfg.accumulation_steps()
        if cfg.accumulation_steps:
            cfg.accumulation_steps = int(cfg.accumulation_steps)
        else:
            cfg.accumulation_steps = 1
        return cfg


@contextlib.contextmanager
def _determinism_context(enabled: bool):
    """Apply PyTorch deterministic settings for the duration of a block and restore."""
    prev_cudnn = torch.backends.cudnn.deterministic
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    try:
        if enabled:
            # deterministic cuBLAS needs a fixed workspace, set before CUDA starts
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = enabled
        # operations without a deterministic version warn instead of failing
        torch.use_deterministic_algorithms(enabled, warn_only=True)
        yield
    finally:
        torch.backends.cudnn.deterministic = prev_cudnn
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        if prev_cublas is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = prev_cublas


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch": torch.random.get_rng_state(),
    }
    if np is not None:
        state["numpy"] = np.random.get_state()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    torch.random.set_rng_state(state["torch"])
    if np is not None and "numpy" in state:
        np.random.set_state(state["numpy"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


class Estimator:
    """
    A class that wraps around pytorch models.
    """

    def __init__(self, model, parameters):
        cfg = EstimatorConfig.from_dict(parameters["estimator_settings"])
        self.config = cfg
        self.seed = cfg.seed
        self.device = cfg.device
        self.deterministic = cfg.deterministic
        self.verbose = cfg.verbose

        caller_rng = _capture_rng_state()
        try:
            with _determinism_context(self.deterministic):
                torch.manual_seed(seed=self.seed)
                random.seed(self.seed)
                if np is not None:
                    np.random.seed(self.seed)

                init_strategy = create_init_strategy(cfg.init_strategy)
                self.model = init_strategy.initialize(model, parameters)
                self.model_spec = getattr(init_strategy, "resolved_spec", None)
                self.model.to(device=self.device)
                self._fit_rng_state = _capture_rng_state()
        finally:
            _restore_rng_state(caller_rng)

        self.model_parameters = parameters["model_parameters"]
        self.estimator_settings = parameters["estimator_settings"]

        self.epochs = cfg.epochs
        self.learning_rate = cfg.learning_rate
        self.weight_decay = cfg.weight_decay
        self.batch_size = cfg.batch_size
        self.train_generator = torch.Generator()
        self.train_generator.manual_seed(self.seed)
        self.base_learning_rate = float(self.learning_rate)
        self.base_weight_decay = float(self.weight_decay)
        self.grad_clip_norm = cfg.grad_clip_norm

        self.accumulation_steps = cfg.accumulation_steps
        self.sub_batch_size = self.batch_size // self.accumulation_steps

        self.init_output_bias = cfg.init_output_bias
        self.base_dropout = float(parameters["model_parameters"].get("dropout", 0.0))

        # A model can declare training settings of its own, as RealMLP does:
        # per-step schedules, optimizer options, and how many batches its
        # data-dependent initialization sees.
        training_settings = getattr(self.model, "training_settings", None) or {}
        self.optimizer_options = dict(training_settings.get("optimizer_options", {}))
        self.lr_schedule_name = training_settings.get("lr_schedule")
        self.dropout_schedule_name = training_settings.get("dropout_schedule")
        self.weight_decay_schedule_name = training_settings.get("weight_decay_schedule")
        self.lr_schedule = get_schedule(self.lr_schedule_name)
        self.dropout_schedule = get_schedule(self.dropout_schedule_name)
        self.weight_decay_schedule = get_schedule(self.weight_decay_schedule_name)
        self.total_steps = 1
        self.global_step = 0
        self.apply_dynamic_schedule = any(
            x is not None
            for x in (
                self.lr_schedule_name,
                self.dropout_schedule_name,
                self.weight_decay_schedule_name,
            )
        )
        self.data_dependent_init_batches = int(
            training_settings.get("data_dependent_init_batches", 8)
        )
        self.data_dependent_init_done = False
        if self.verbose:
            self._log_model_training_configuration()

        early_stopping = None
        if cfg.early_stopping is not None:
            use_es = cfg.early_stopping.get(
                "use_early_stopping", cfg.early_stopping.get("useEarlyStopping", True)
            )
            if use_es:
                es_params = dict(cfg.early_stopping.get("params", {}))
                es_params.setdefault("verbose", self.verbose)
                early_stopping = {
                    **cfg.early_stopping,
                    "params": es_params,
                }

        scheduler_cfg = None
        if cfg.scheduler is not None:
            scheduler_cfg = {
                **cfg.scheduler,
                "params": dict(cfg.scheduler.get("params", {})),
            }
        self.metric = None
        if cfg.metric is not None:
            self.metric = cfg.metric
            if isinstance(self.metric, str):
                if self.metric == "auc":
                    self.metric = {"name": "auc", "mode": "max"}
                elif self.metric == "loss":
                    self.metric = {"name": "loss", "mode": "min"}
            if scheduler_cfg is not None:
                scheduler_cfg["params"]["mode"] = self.metric["mode"]
            if early_stopping is not None:
                early_stopping["params"]["mode"] = self.metric["mode"]

        self.optimizer = self._create_optimizer(cfg.optimizer)
        self.criterion = cfg.criterion(reduction="sum")

        self.use_external_lr_scheduler = (
            scheduler_cfg is not None
            and not (self.apply_dynamic_schedule and self.lr_schedule_name is not None)
        )
        if self.use_external_lr_scheduler:
            self.scheduler = scheduler_cfg["fun"](
                self.optimizer, **scheduler_cfg["params"]
            )
        else:
            self.scheduler = None

        if early_stopping is not None:
            self.early_stopper = EarlyStopping(**early_stopping["params"])
        else:
            self.early_stopper = None

        self.best_score = None
        self.best_epoch = None
        if cfg.compile:
            self.model = torch.compile(self.model, dynamic=False)

    def _log_model_training_configuration(self):
        if isinstance(self.model, BaseModel):
            self.model.log_training_config()
        elif hasattr(self.model, "log_training_config"):
            self.model.log_training_config()

    def _create_optimizer(self, optimizer_class):
        params = self.model.parameters()
        if isinstance(self.model, BaseModel):
            param_groups = self.model.get_optimizer_param_groups()
        elif hasattr(self.model, "get_optimizer_param_groups"):
            param_groups = self.model.get_optimizer_param_groups()
        else:
            param_groups = None
        if param_groups is not None and len(param_groups) > 0:
            params = param_groups
        if isinstance(params, list):
            for group in params:
                group.setdefault(
                    "lr",
                    self.learning_rate * group.get("lr_factor", 1.0),
                )
                group.setdefault(
                    "weight_decay",
                    self.weight_decay * group.get("wd_factor", 1.0),
                )

        kwargs = {
            "params": params,
            "lr": self.learning_rate,
            "weight_decay": self.weight_decay,
        }
        kwargs.update(self._accepted_optimizer_options(optimizer_class))
        return optimizer_class(**kwargs)

    def _accepted_optimizer_options(self, optimizer_class):
        """The model's optimizer options that ``optimizer_class`` takes.

        A model's options are meant for the optimizer it was designed with, such as
        RealMLP's betas for AdamW. Another optimizer may not take them.
        """
        parameters = inspect.signature(optimizer_class).parameters
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
            return dict(self.optimizer_options)
        ignored = sorted(key for key in self.optimizer_options if key not in parameters)
        if ignored:
            warnings.warn(
                f"{getattr(optimizer_class, '__name__', optimizer_class)} does not take "
                f"the option(s) {', '.join(ignored)} of {type(self.model).__name__}, "
                "which are ignored."
            )
        return {
            key: value
            for key, value in self.optimizer_options.items()
            if key in parameters
        }

    def _compute_loss(self, predictions, targets):
        if isinstance(self.model, BaseModel) or hasattr(self.model, "compute_loss"):
            return self.model.compute_loss(
                predictions=predictions,
                targets=targets,
                criterion=self.criterion,
            )
        return self.criterion(predictions.squeeze(), targets.float())

    def _prediction_scores(self, predictions):
        if isinstance(self.model, BaseModel) or hasattr(self.model, "prediction_scores"):
            scores = self.model.prediction_scores(predictions)
        else:
            scores = predictions.squeeze()
        return scores.reshape(-1)

    def _apply_step_hparams(self):
        if not self.apply_dynamic_schedule:
            return
        t = self.global_step / max(self.total_steps - 1, 1)
        lr_scale = self.lr_schedule(t)
        wd_scale = self.weight_decay_schedule(t)
        drop_scale = self.dropout_schedule(t)
        for group in self.optimizer.param_groups:
            group["lr"] = self.base_learning_rate * group.get("lr_factor", 1.0) * lr_scale
            group["weight_decay"] = self.base_weight_decay * group.get("wd_factor", 1.0) * wd_scale
        if isinstance(self.model, BaseModel) or hasattr(self.model, "set_dropout"):
            self.model.set_dropout(self.base_dropout * drop_scale)

    def _maybe_run_data_dependent_init(self, dataloader):
        if self.data_dependent_init_done:
            return
        if isinstance(self.model, BaseModel):
            if not self.model.uses_data_dependent_init:
                return
        elif not hasattr(self.model, "data_dependent_init"):
            return
        sampled_batches = []
        max_batches = max(1, self.data_dependent_init_batches)
        for batch_index, batch in enumerate(dataloader):
            if batch_index >= max_batches:
                break
            split_batch = self.split_batch(batch)
            for sub_batch in split_batch:
                sub_batch = batch_to_device(sub_batch, device=self.device)
                sampled_batches.append(sub_batch[0])

        if len(sampled_batches) == 0:
            return
        # the model initializes itself with its own settings
        with torch.no_grad():
            self.model.data_dependent_init(sampled_batches)
        self.data_dependent_init_done = True

    def _maybe_init_output_bias(self, dataset):
        """Start the output bias at the log-odds of the outcome rate of ``dataset``.

        A newly initialized network predicts a risk of about 50%. With a rare outcome
        and few optimizer steps per epoch, the first epochs go into lowering every
        prediction to the outcome rate. The validation AUROC barely moves meanwhile,
        so early stopping can end training before the model ranks patients at all.
        Models with their own loss or probabilities are left as they are.
        """
        if not self.init_output_bias:
            return
        if isinstance(self.model, BaseModel):
            if not self.model.supports_output_bias_init:
                return
        elif hasattr(self.model, "compute_loss") or hasattr(
            self.model, "predict_proba_from_output"
        ):
            return
        layer = output_layer(self.model)
        targets = dataset_targets(dataset)
        if layer is None or layer.bias is None or layer.out_features != 1 or targets is None:
            return
        rate = targets.float().mean().item()
        if not 0.0 < rate < 1.0:
            return
        with torch.no_grad():
            layer.bias.fill_(math.log(rate / (1.0 - rate)))

    def _train_dataloader(self, dataset):
        if len(dataset) == 0:
            raise ValueError("Cannot train on an empty dataset")
        return DataLoader(
            dataset=dataset,
            batch_size=None,
            sampler=BatchSampler(
                sampler=RandomSampler(dataset, generator=self.train_generator),
                batch_size=self.batch_size,
                # keep the only batch when the data is smaller than one batch
                drop_last=len(dataset) > self.batch_size,
            ),
            pin_memory=(torch.device(self.device).type == "cuda"),
        )

    def _keep_best_checkpoint(self, checkpoints, all_scores, epoch):
        """Copy the current weights if this epoch is the best one so far.

        state_dict() shares storage with the live parameters, so a checkpoint
        has to be a copy to survive later optimizer steps. Only the best
        checkpoint is retained to avoid holding one model per epoch in memory.
        """
        candidates = [*checkpoints, epoch]
        metric_values = [all_scores[i]["metric"] for i in candidates]
        best = candidates[select_best_epoch(metric_values, self.metric["mode"])]
        if best != epoch:
            return
        checkpoints.clear()
        checkpoints[epoch] = {
            name: value.detach().cpu().clone()
            if torch.is_tensor(value)
            else copy.deepcopy(value)
            for name, value in self.model.state_dict().items()
        }

    def fit(self, dataset, test_dataset):
        caller_rng = _capture_rng_state()
        try:
            with _determinism_context(self.deterministic):
                _restore_rng_state(self._fit_rng_state)
                self._fit_impl(dataset, test_dataset)
                self._fit_rng_state = _capture_rng_state()
        finally:
            _restore_rng_state(caller_rng)

    def _fit_impl(self, dataset, test_dataset):
        train_dataloader = self._train_dataloader(dataset)
        test_dataloader = DataLoader(
            dataset=test_dataset,
            batch_size=None,
            sampler=BatchSampler(
                sampler=SequentialSampler(test_dataset),
                batch_size=self.batch_size,
                drop_last=False,
            ),
            pin_memory=(torch.device(self.device).type == "cuda"),
        )
        self._maybe_run_data_dependent_init(train_dataloader)
        self._maybe_init_output_bias(dataset)
        self.total_steps = max(1, self.epochs * len(train_dataloader))
        self.global_step = 0

        trained_epochs = dict()
        times = list()
        learning_rates = list()
        all_scores = list()
        model_state_dict = dict()
        for epoch in range(self.epochs):
            start_time = time.time()
            training_loss = self.fit_epoch(train_dataloader)
            scores = self.score(test_dataloader)
            end_time = time.time()
            delta_time = end_time - start_time
            lr = self.optimizer.param_groups[0]["lr"]
            if self.verbose:
                self.print_progress(scores, training_loss, delta_time, epoch)
            if self.scheduler is not None:
                self.scheduler.step(scores["metric"])
            all_scores.append(scores)
            learning_rates.append(lr)
            times.append(round(delta_time, 3))

            if self.early_stopper:
                self.early_stopper(scores["metric"])
                if self.early_stopper.improved:
                    self._keep_best_checkpoint(model_state_dict, all_scores, epoch)
                    trained_epochs[epoch] = epoch
                if self.early_stopper.early_stop:
                    if self.verbose:
                        print("Early stopping, validation metric stopped improving")
                        print(
                            f"Average time per epoch was: {torch.mean(torch.as_tensor(times)).item():.2f} seconds"
                        )
                    self.finish_fit(
                        all_scores, model_state_dict, trained_epochs, learning_rates
                    )
                    return
            else:
                self._keep_best_checkpoint(model_state_dict, all_scores, epoch)
                trained_epochs[epoch] = epoch
        if self.verbose:
            print(
                f"Average time per epoch was: {torch.mean(torch.as_tensor(times)).item()} seconds"
            )
        self.finish_fit(all_scores, model_state_dict, trained_epochs, learning_rates)
        return

    def fit_epoch(self, dataloader):
        total_loss = 0.0
        num_observations = 0
        self.model.train()
        self.optimizer.zero_grad()
        for batch in tqdm(dataloader, disable=not self.verbose):
            self._apply_step_hparams()
            split_batch = self.split_batch(batch)
            accumulated_loss = 0
            for sub_batch in split_batch:
                sub_batch = batch_to_device(sub_batch, device=self.device)
                out = self.model(sub_batch[0])
                loss = self._compute_loss(out, sub_batch[1])
                loss.backward()
                accumulated_loss += loss.detach()
                num_observations += sub_batch[1].numel()

            if self.grad_clip_norm is not None and self.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()
            self.optimizer.zero_grad()
            if self.apply_dynamic_schedule:
                self.global_step += 1
            total_loss += float(accumulated_loss)
        return total_loss / max(num_observations, 1)

    def score(self, dataloader):
        with torch.no_grad():
            total_loss = 0.0
            num_observations = 0
            predictions = list()
            targets = list()
            self.model.eval()
            for batch in tqdm(dataloader, disable=not self.verbose):
                split_batch = self.split_batch(batch)
                for sub_batch in split_batch:
                    sub_batch = batch_to_device(sub_batch, device=self.device)
                    pred = self.model(sub_batch[0])
                    predictions.append(self._prediction_scores(pred))
                    # a single-row batch has a 0-d target, which cannot be concatenated
                    targets.append(sub_batch[1].reshape(-1))
                    total_loss += float(self._compute_loss(pred, sub_batch[1]).detach())
                    num_observations += sub_batch[1].numel()
            mean_loss = total_loss / max(num_observations, 1)
            predictions = torch.concat(predictions)
            targets = torch.concat(targets)
            auc = compute_auc(targets.cpu(), predictions.cpu())
            scores = dict()
            if self.metric:
                if self.metric["name"] == "auc":
                    scores["metric"] = auc
                elif self.metric["name"] == "loss":
                    scores["metric"] = mean_loss
                else:
                    metric = self.metric["fun"](predictions, targets)
                    scores["metric"] = metric
            scores["auc"] = auc
            scores["loss"] = mean_loss
            return scores

    def finish_fit(self, scores, model_state_dict, epoch, learning_rates):
        if not isinstance(model_state_dict, dict):
            model_state_dict = dict(enumerate(model_state_dict))
        # only epochs with a retained checkpoint can be restored
        checkpointed_epochs = sorted(model_state_dict)
        metric_values = [scores[i]["metric"] for i in checkpointed_epochs]
        if self.metric["mode"] in ("max", "min"):
            best_epoch_index = checkpointed_epochs[
                select_best_epoch(metric_values, self.metric["mode"])
            ]
        else:
            raise ValueError(f"Unknown metric mode: {self.metric['mode']}")

        best_model_state_dict = model_state_dict[best_epoch_index]
        self.model.load_state_dict(best_model_state_dict)

        self.best_epoch = epoch[best_epoch_index]
        self.best_score = {
            "loss": scores[best_epoch_index]["loss"],
            "auc": scores[best_epoch_index]["auc"],
        }
        metric_name = self.metric["name"] if self.metric else "auc"
        if self.verbose:
            print(f"Loaded best model (based on {metric_name}) from epoch {self.best_epoch}")
            print(f"ValLoss: {self.best_score['loss']}")
            print(f"valAUC: {self.best_score['auc']}")
        if (
            self.metric
            and self.metric["name"] != "auc"
            and self.metric["name"] != "loss"
        ):
            self.best_score[self.metric["name"]] = scores[best_epoch_index]["metric"]
            if self.verbose:
                print(f"{self.metric['name']}: {self.best_score[self.metric['name']]}")
        return

    def print_progress(self, scores, training_loss, delta_time, current_epoch):
        if (
            self.metric
            and self.metric["name"] != "auc"
            and self.metric["name"] != "loss"
        ):
            print(
                f"Epochs: {current_epoch} | Val {self.metric['name']}: {scores['metric']:.3f} "
                f"| Val AUC: {scores['auc']:.3f} | Val Loss: {scores['loss']:.3f} "
                f"| Train Loss: {training_loss:.3f} | Time: {delta_time:.3f} seconds "
                f"| LR: {self.optimizer.param_groups[0]['lr']}"
            )
        else:
            print(
                f"Epochs: {current_epoch} "
                f"| Val AUC: {scores['auc']:.3f} "
                f"| Val Loss: {scores['loss']:.3f} "
                f"| Train Loss: {training_loss:.3f} "
                f"| Time: {delta_time:.3f} seconds "
                f"| LR: {self.optimizer.param_groups[0]['lr']}"
            )
        return

    def split_batch(self, batch):
        if self.accumulation_steps > 1 and len(batch[0]["feature_ids"]) > self.sub_batch_size:
            data, labels = batch
            split_data = {key: list(torch.split(value, self.sub_batch_size))
                          for key, value in data.items() if value is not None}
            split_labels = list(torch.split(labels, self.sub_batch_size))

            sub_batches = []
            for i in range(len(split_labels)):
                sub_batch = {key: value[i] for key, value in split_data.items()}
                sub_batch = [sub_batch, split_labels[i]]
                sub_batches.append(sub_batch)
        else:
            sub_batches = [batch]
        return sub_batches

    def save(self, path, name=None):
        return save_model(
            path=path,
            model=self.model,
            model_spec=self.model_spec,
            device=self.device,
            batch_size=self.sub_batch_size,
        )

    def predict_proba(self, dataset, verbose: bool | None = None):
        return run_predict_proba(
            model=self.model,
            dataset=dataset,
            batch_size=self.sub_batch_size,
            device=self.device,
            verbose=self.verbose if verbose is None else bool(verbose),
        )

    def predict(self, dataset, threshold=None):
        predictions = self.predict_proba(dataset)

        if threshold is None:
            # use outcome rate
            threshold = dataset.target.sum().item() / len(dataset)
        predicted_class = predictions > threshold
        return predicted_class


def output_layer(model):
    """The final linear layer of a model with a ``head``, or None if there is none."""
    model = getattr(model, "_orig_mod", model)  # compiled models wrap the original
    head = getattr(model, "head", None)
    if isinstance(head, torch.nn.Linear):
        return head
    linear = getattr(head, "linear", None)
    return linear if isinstance(linear, torch.nn.Linear) else None


def dataset_targets(dataset):
    """The labels of a dataset or of a Subset of one, or None if they are not available."""
    if isinstance(dataset, torch.utils.data.Subset):
        targets = dataset_targets(dataset.dataset)
        if targets is None:
            return None
        return targets[torch.as_tensor(dataset.indices, dtype=torch.long)]
    return getattr(dataset, "target", None)


class EarlyStopping:
    def __init__(self, patience=3, delta=0, verbose=True, mode="max", min_epochs=0):
        self.patience = patience
        self.counter = 0
        self.verbose = verbose
        self.best_score = None
        self.early_stop = False
        self.improved = False
        self.delta = delta
        self.previous_score = 0
        self.mode = mode
        self.min_epochs = min_epochs
        self.epochs_seen = 0

    def __call__(self, metric):
        # called once per completed training epoch
        self.epochs_seen += 1
        if self.mode == "max":
            score = metric
        else:
            score = -1 * metric
        if self.best_score is None:
            self.best_score = score
            self.improved = True
        elif score < (self.best_score + self.delta):
            self.counter += 1
            self.improved = False
            if self.verbose:
                print(
                    f"Early stopping counter: {self.counter}" f" out of {self.patience}"
                )
            if self.counter >= self.patience and self.epochs_seen >= self.min_epochs:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
            self.improved = True
        self.previous_score = score


def compute_auc(y_true, y_pred):
    """
    Computes the AUC score for binary classification predictions with a fast algorithm.
    Positive-negative pairs with tied scores get half credit.
    Args:
    y_true (torch.Tensor): True binary labels.
    y_pred (torch.Tensor): Predicted scores.
    Returns:
    float: Computed AUC score.
    """
    # Ensure inputs are sorted by predicted score
    sorted_scores, sorted_indices = torch.sort(y_pred, descending=True)
    y_true_sorted = y_true[sorted_indices].to(dtype=torch.double)

    # Count the positive and negative examples within each group of equal scores
    _, group_index, group_sizes = torch.unique_consecutive(
        sorted_scores, return_inverse=True, return_counts=True
    )
    positives = torch.zeros_like(group_sizes, dtype=torch.double).index_add_(
        0, group_index, y_true_sorted
    )
    negatives = group_sizes.to(dtype=torch.double) - positives

    # a negative ranks below the positives in earlier groups and ties with the
    # positives in its own group
    preceding_positives = torch.cumsum(positives, 0) - positives
    num_crossings = (negatives * (preceding_positives + 0.5 * positives)).sum()

    # Compute AUC
    auc = num_crossings / (positives.sum() * negatives.sum())
    return auc


def select_best_epoch(metric_values, mode):
    if mode not in ("max", "min"):
        raise ValueError(f"Unknown mode: {mode}")
    finite = [
        (i, float(value))
        for i, value in enumerate(metric_values)
        if not math.isnan(float(value))
    ]
    if not finite:
        # e.g. AUC is undefined on a single-class validation holdout
        return len(metric_values) - 1
    best_metric = (
        max(v for _, v in finite)
        if mode == "max"
        else min(v for _, v in finite)
    )
    return max(i for i, v in finite if v == best_metric)


def fit_estimator(estimator, train, test):
    # after an out-of-memory error, R frees the memory once it has dropped the
    # error, whose traceback still refers to this fit
    estimator.fit(train, test)
    return estimator
