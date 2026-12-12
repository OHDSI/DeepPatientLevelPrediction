# Copyright 2022-2026 Observational Health Data Sciences and Informatics
# SPDX-License-Identifier: Apache-2.0

import random

import torch
from torch.optim.lr_scheduler import _LRScheduler
from tqdm import tqdm

from Estimator import (
    _capture_rng_state,
    _determinism_context,
    _restore_rng_state,
    batch_to_device,
)


class ExponentialSchedulerPerBatch(_LRScheduler):
    def __init__(self, optimizer, end_lr, num_iter):
        self.end_lr = end_lr
        self.num_iter = num_iter
        super(ExponentialSchedulerPerBatch, self).__init__(optimizer, last_epoch=-1)

    def get_lr(self):
        r = self.last_epoch / (self.num_iter - 1)
        return [base_lr * (self.end_lr / base_lr) ** r for base_lr in self.base_lrs]


class LrFinder:
    def __init__(self, estimator, lr_settings=None):
        self.first_batch = None
        if lr_settings is None:
            lr_settings = {}
        self.min_lr = lr_settings.get("min_lr", 1e-7)
        self.max_lr = lr_settings.get("max_lr", 1)
        self.num_lr = lr_settings.get("num_lr", 100)
        self.smooth = lr_settings.get("smooth", 0.05)
        self.divergence_threshold = lr_settings.get("divergence_threshold", 4)
        self.seed = estimator.seed
        self.verbose = bool(getattr(estimator, "verbose", True))
        if self.num_lr < 20:
            self.min_factor = 0
        else:
            self.min_factor = 5

        for group in estimator.optimizer.param_groups:
            group['lr'] = self.min_lr

        estimator.scheduler = ExponentialSchedulerPerBatch(
            estimator.optimizer, self.max_lr, self.num_lr
        )
        if estimator.accumulation_steps > 1:
            self.accumulation_steps = estimator.accumulation_steps
        else:
            self.accumulation_steps = 1
        self.estimator = estimator
        self.losses = None
        self.loss_index = None

    def get_lr(self, dataset):
        batch_size = min(len(dataset), self.estimator.batch_size)
        accumulation_steps = min(self.accumulation_steps, max(1, batch_size))
        sub_batch_size = max(1, batch_size // accumulation_steps)
        batch_index = torch.arange(0, len(dataset), 1).tolist()
        rng = random.Random(self.seed)
        caller_rng = _capture_rng_state()
        try:
            with _determinism_context(self.estimator.deterministic):
                torch.manual_seed(seed=self.seed)
                losses = torch.empty(size=(self.num_lr,), dtype=torch.float)
                lrs = torch.empty(size=(self.num_lr,), dtype=torch.float)
                self.estimator.optimizer.zero_grad()
                best_loss = float("inf")
                for i in tqdm(range(self.num_lr), disable=not self.verbose):
                    loss_value = 0
                    random_batch = rng.sample(batch_index, batch_size)
                    for j in range(accumulation_steps):
                        start = j * sub_batch_size
                        end = (
                            batch_size
                            if j == accumulation_steps - 1
                            else (j + 1) * sub_batch_size
                        )
                        batch = dataset[random_batch[start:end]]
                        batch = batch_to_device(batch, self.estimator.device)

                        out = self.estimator.model(batch[0])
                        # the model's own loss, such as RealMLP's, with any label smoothing
                        loss = self.estimator._compute_loss(out, batch[1])
                        loss.backward()
                        loss_value += loss.item()
                    loss_value = loss_value / accumulation_steps
                    if self.smooth is not None and i != 0:
                        losses[i] = (
                            self.smooth * loss_value + (1 - self.smooth) * losses[i - 1]
                        )
                    else:
                        losses[i] = loss_value
                    lrs[i] = self.estimator.optimizer.param_groups[0]["lr"]

                    self.estimator.optimizer.step()
                    self.estimator.optimizer.zero_grad()
                    self.estimator.scheduler.step()

                    if losses[i] < best_loss:
                        best_loss = losses[i]

                    if losses[i] > (self.divergence_threshold * best_loss):
                        if self.verbose:
                            print(
                                f"Loss diverged - stopped early - iteration {i} out of {self.num_lr}"
                            )
                        break
        finally:
            _restore_rng_state(caller_rng)

        smallest_gradient = suggest_lr_index(losses[: i + 1], self.min_factor)
        suggested_lr = lrs[smallest_gradient]
        self.losses = losses[:i]
        self.loss_index = smallest_gradient
        self.lrs = lrs
        return suggested_lr.item()


def suggest_lr_index(losses, min_factor):
    """Index of the steepest loss decrease before the minimum of a learning rate search.

    The search ends ``min_factor`` steps before the minimum so the suggestion is not
    taken from the flat region around it. When the minimum comes too early to leave
    that margin, the steps up to the minimum are searched instead.
    """
    global_minimum = int(torch.argmin(losses))
    if global_minimum == 0:
        return 0
    end = global_minimum - min_factor
    if end < 1:
        end = global_minimum
    gradient = torch.diff(losses[: end + 1])
    return int(torch.argmin(gradient))


def get_lr(estimator,
           dataset,
           lr_settings):
    lr_finder = LrFinder(estimator, lr_settings=lr_settings)
    return lr_finder.get_lr(dataset)

