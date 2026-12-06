# Copyright 2026 Observational Health Data Sciences and Informatics
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn


def mean_pool_tokens(tokens: torch.Tensor, feature_ids: torch.Tensor) -> torch.Tensor:
    """Return the mean of non-padding token embeddings for each patient."""
    lengths = (feature_ids != 0).sum(dim=1, keepdim=True).clamp_min(1)
    return tokens.sum(dim=1) / lengths.to(dtype=tokens.dtype)


class BaseModel(nn.Module):
    """Base class documenting the optional hooks ``Estimator`` and ``Predictor`` use.

    Subclasses only need to override what differs from standard single-logit
    binary classification. Plain ``nn.Module`` models remain supported with the
    same defaults.
    """

    # Model-specific training settings (e.g. per-step schedules, optimizer
    # options, data-dependent initialization batch count).
    training_settings: dict = {}

    # Whether Estimator may initialize a single-logit linear head bias to the
    # log-odds of the training outcome rate.
    supports_output_bias_init: bool = True

    # Whether Estimator should collect initial batches and call
    # data_dependent_init() before epoch 0.
    uses_data_dependent_init: bool = False

    def get_optimizer_param_groups(self):
        """Return custom optimizer parameter groups, or None for ``self.parameters()``."""
        return None

    def compute_loss(self, predictions, targets, criterion):
        return criterion(predictions.squeeze(), targets.float())

    def prediction_scores(self, predictions):
        return predictions.squeeze()

    def predict_proba_from_output(self, predictions):
        return torch.sigmoid(predictions.squeeze())

    def data_dependent_init(self, sampled_batches):
        return None

    def log_training_config(self):
        return None

    def set_dropout(self, p: float):
        return None

    def reset_head(self):
        raise NotImplementedError(
            f"{type(self).__name__} does not implement reset_head() for fine-tuning"
        )
