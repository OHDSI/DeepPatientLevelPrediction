# @file RealMLP.R
#
# Copyright 2025 Observational Health Data Sciences and Informatics
#
# This file is part of DeepPatientLevelPrediction
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#' Create RealMLP Settings
#'
#' Creates model and hyperparameter-search settings for RealMLP binary
#' classification.
#'
#' @details Preprocessing, including robust scaling and clipping, is handled
#'   upstream.
#'
#' @references
#' Holzmüller D, Grinsztajn L, Steinwart I (2024). Better by Default: Strong
#' Pre-Tuned MLPs and Boosted Trees on Tabular Data.
#' \doi{10.48550/arXiv.2407.04491}.
#'
#' @param numLayers Number of hidden layers (default `3L`).
#' @param sizeHidden Width of each hidden layer (default `256L`).
#' @param dropout Base dropout probability (default `0.15`; scheduled with a
#'   flat-cosine schedule).
#' @param sizeEmbedding Embedding dimension for compatibility with the shared
#'   embedding layer (default `64L`).
#' @param labelSmoothing Label-smoothing epsilon (default `0.0`).
#' @param numericEmbeddingMode Numeric token embedding mode: `"scale"`,
#'   `"pl"` (periodic-linear), or `"pbld"` (periodic-linear-bias-dense).
#' @param numericNumFrequencies Number of periodic frequencies for `"pl"` and
#'   `"pbld"` numeric embeddings.
#' @param numericPeriodicInitStd Standard deviation used to initialize periodic
#'   frequencies.
#' @param numericPbldHiddenDim Hidden width for each per-feature `"pbld"`
#'   block.
#' @param numericPbldEmbeddingDim Low-dimensional `"pbld"` output width before
#'   projection.
#' @param dataDependentInitMode Data-dependent initialization mode:
#'   `"paper_lsuv"` (layer-sequential unit-variance) or `"current"`.
#' @param dataDependentInitTargetVar Target pre-activation variance per neuron.
#' @param dataDependentInitMaxRows Maximum sampled rows used for initialization
#'   statistics (`0` uses all sampled rows).
#' @param dataDependentInitGainClip Optional clip on layer-sequential
#'   unit-variance gain multipliers (values greater than `1` enable clipping).
#' @param dataDependentInitBiasRefitSteps Number of bias-recentering iterations
#'   during data-dependent initialization.
#' @param scalingLrMult Learning-rate multiplier for feature-scaling parameters
#'   (default `6.0`).
#' @param biasLrMult Learning-rate multiplier for bias parameters (default
#'   `0.1`).
#' @param actLrMult Learning-rate multiplier for parametric activation
#'   parameters (default `0.1`).
#' @param embeddingLrMult Learning-rate multiplier for embedding parameters
#'   (default `0.1`).
#' @param paperMode If `TRUE`, enforce paper-aligned defaults where possible.
#' @param tokenAggregation Token aggregation mode: `"auto"`, `"mean"`, `"sum"`,
#'   or `"sum_len_norm"`.
#' @param featureScaleMode Feature scale mode: `"auto"`, `"scalar"`, or
#'   `"vector"`.
#' @param estimatorSettings Estimator settings created by [setEstimator()].
#'   The default trains as in the RealMLP paper: AdamW with learning rate
#'   2e-3 and weight decay 0.02, batches of 256 and 256 epochs, keeping the
#'   epoch with the lowest validation loss. RealMLP follows its own
#'   learning-rate schedule, so a `scheduler` is ignored with a warning, and
#'   its own loss, so `criterion` is not used. Early stopping is possible, but
#'   the paper trains for all epochs.
#'
#' @return A `modelSettings` S3 list for use with `PatientLevelPrediction`,
#'   containing `param` (the hyperparameter grid) and `settings` (the model
#'   class, estimator settings, and `PatientLevelPrediction` interface hooks).
#'
#' @examples
#' realMlpSettings <- setRealMLP(
#'   sizeHidden = c(128, 256),
#'   dropout = c(0.1, 0.2)
#' )
#' realMlpSettings$param$sizeHidden
#' @export
setRealMLP <- function(
  numLayers = 3L,
  sizeHidden = 256L,
  dropout = 0.15,
  sizeEmbedding = 64L,
  labelSmoothing = 0.0,
  numericEmbeddingMode = "scale",
  numericNumFrequencies = 8L,
  numericPeriodicInitStd = 0.1,
  numericPbldHiddenDim = 16L,
  numericPbldEmbeddingDim = 4L,
  dataDependentInitMode = "paper_lsuv",
  dataDependentInitTargetVar = 1.0,
  dataDependentInitMaxRows = 65536L,
  dataDependentInitGainClip = 10.0,
  dataDependentInitBiasRefitSteps = 2L,
  scalingLrMult = 6.0,
  biasLrMult = 0.1,
  actLrMult = 0.1,
  embeddingLrMult = 0.1,
  paperMode = TRUE,
  tokenAggregation = "auto",
  featureScaleMode = "auto",
  estimatorSettings = setEstimator(
    learningRate = 2e-3,
    weightDecay = 0.02,
    batchSize = 256L,
    epochs = 256L,
    scheduler = NULL,
    earlyStopping = NULL,
    metric = "loss"
  )
) {
  checkIsClass(numLayers, c("integer", "numeric"))
  checkHigherEqual(numLayers, 1)
  checkIsClass(sizeHidden, c("integer", "numeric"))
  checkHigherEqual(sizeHidden, 1)
  checkIsClass(dropout, "numeric")
  checkHigherEqual(dropout, 0)
  checkLower(dropout, 1)
  checkIsClass(sizeEmbedding, c("integer", "numeric"))
  checkHigherEqual(sizeEmbedding, 1)
  checkIsClass(labelSmoothing, "numeric")
  checkHigherEqual(labelSmoothing, 0)
  if (any(labelSmoothing > 1)) {
    stop("labelSmoothing needs to be <= 1")
  }
  checkIsClass(numericEmbeddingMode, "character")
  if (!all(numericEmbeddingMode %in% c("scale", "pl", "pbld"))) {
    stop("numericEmbeddingMode has incorrect value")
  }
  checkIsClass(numericNumFrequencies, c("integer", "numeric"))
  checkHigherEqual(numericNumFrequencies, 1)
  checkIsClass(numericPeriodicInitStd, "numeric")
  checkHigherEqual(numericPeriodicInitStd, 0)
  checkIsClass(numericPbldHiddenDim, c("integer", "numeric"))
  checkHigherEqual(numericPbldHiddenDim, 1)
  checkIsClass(numericPbldEmbeddingDim, c("integer", "numeric"))
  checkHigherEqual(numericPbldEmbeddingDim, 1)
  checkIsClass(dataDependentInitMode, "character")
  if (!all(dataDependentInitMode %in% c("paper_lsuv", "current"))) {
    stop("dataDependentInitMode has incorrect value")
  }
  checkIsClass(dataDependentInitTargetVar, "numeric")
  checkHigher(dataDependentInitTargetVar, 0)
  checkIsClass(dataDependentInitMaxRows, c("integer", "numeric"))
  checkHigherEqual(dataDependentInitMaxRows, 0)
  checkIsClass(dataDependentInitGainClip, "numeric")
  checkHigherEqual(dataDependentInitGainClip, 0)
  checkIsClass(dataDependentInitBiasRefitSteps, c("integer", "numeric"))
  checkHigherEqual(dataDependentInitBiasRefitSteps, 1)
  checkIsClass(scalingLrMult, "numeric")
  checkHigherEqual(scalingLrMult, 0)
  checkIsClass(biasLrMult, "numeric")
  checkHigherEqual(biasLrMult, 0)
  checkIsClass(actLrMult, "numeric")
  checkHigherEqual(actLrMult, 0)
  checkIsClass(embeddingLrMult, "numeric")
  checkHigherEqual(embeddingLrMult, 0)
  checkIsClass(paperMode, "logical")
  checkIsClass(tokenAggregation, "character")
  if (!all(tokenAggregation %in% c("auto", "mean", "sum", "sum_len_norm"))) {
    stop("tokenAggregation has incorrect value")
  }
  checkIsClass(featureScaleMode, "character")
  if (!all(featureScaleMode %in% c("auto", "scalar", "vector"))) {
    stop("featureScaleMode has incorrect value")
  }
  if (!isDelayedNull(estimatorSettings$scheduler)) {
    warning(
      "RealMLP follows its own learning-rate schedule, so the scheduler in ",
      "`estimatorSettings` is ignored.",
      call. = FALSE
    )
    estimatorSettings$scheduler <- delaySetting(rlang::quo(NULL))
  }

  # RealMLP's own training settings are model parameters, which RealMLP reads
  paramGrid <- list(
    numLayers = as.integer(numLayers),
    sizeHidden = as.integer(sizeHidden),
    dropout = dropout,
    sizeEmbedding = as.integer(sizeEmbedding),
    labelSmoothing = labelSmoothing,
    numericEmbeddingMode = numericEmbeddingMode,
    numericNumFrequencies = as.integer(numericNumFrequencies),
    numericPeriodicInitStd = numericPeriodicInitStd,
    numericPbldHiddenDim = as.integer(numericPbldHiddenDim),
    numericPbldEmbeddingDim = as.integer(numericPbldEmbeddingDim),
    dataDependentInitMode = dataDependentInitMode,
    dataDependentInitTargetVar = dataDependentInitTargetVar,
    dataDependentInitMaxRows = as.integer(dataDependentInitMaxRows),
    dataDependentInitGainClip = dataDependentInitGainClip,
    dataDependentInitBiasRefitSteps = as.integer(dataDependentInitBiasRefitSteps),
    scalingLrMult = scalingLrMult,
    biasLrMult = biasLrMult,
    actLrMult = actLrMult,
    embeddingLrMult = embeddingLrMult,
    paperMode = paperMode,
    tokenAggregation = tokenAggregation,
    featureScaleMode = featureScaleMode
  )
  # RealMLP() replaces mean by sum in paper mode, which models saved before
  # this check rely on
  if (TRUE %in% paperMode && "mean" %in% tokenAggregation) {
    stop(
      "tokenAggregation = \"mean\" can't be combined with paperMode = TRUE, ",
      "which sums the tokens. Use \"auto\", \"sum\" or \"sum_len_norm\"."
    )
  }
  createDeepModelSettings(
    modelClass = "RealMLP",
    paramGrid = paramGrid,
    estimatorSettings = estimatorSettings
  )
}

