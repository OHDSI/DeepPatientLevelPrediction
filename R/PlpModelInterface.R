# @file PlpModelInterface.R
#
# Copyright 2026 Observational Health Data Sciences and Informatics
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

# The hooks of PatientLevelPrediction's model interface. PatientLevelPrediction
# runs the hyperparameter search, the cross-validation and the final fit, and
# calls these to prepare the data, to fit one candidate and to predict.

#' Prepare Training Data for a Deep Learning Model
#'
#' The `prepareData` hook of the package's models for
#' `PatientLevelPrediction`: it maps the covariates to columns and builds the
#' PyTorch dataset that [trainDeepEstimator()] and [predictDeepEstimator()] use.
#'
#' @param trainData A training-data object from `PatientLevelPrediction`.
#' @param map Unused; the mapping of a fine-tuned model comes from `settings`.
#' @param settings The `settings` of the model settings.
#'
#' @return A named list with `dataMatrix` (a `deepData` object wrapping the
#'   prepared PyTorch dataset), `labels` (the training cohort labels data
#'   frame), and `covariateRef` (the covariate reference data frame ordered by
#'   `columnId`).
#' @keywords internal
#' @export
prepareDeepData <- function(trainData, map = NULL, settings) {
  if (!inherits(trainData$covariateData, "CovariateData")) {
    stop("trainData$covariateData must be a CovariateData object")
  }
  mapping <- NULL
  if (!is.null(settings$sourceModelPath)) {
    # a fine-tuned model keeps the columns of the model it starts from
    mapping <- utils::read.csv(
      file.path(settings$sourceModelPath, "covariateImportance.csv")
    )[, c("columnId", "covariateId")]
  }
  mappedData <- PatientLevelPrediction::MapIds(
    covariateData = trainData$covariateData,
    cohort = trainData$labels,
    mapping = mapping
  )
  dataset <- createDataset(
    data = mappedData,
    labels = trainData$labels,
    temporalSettings = settings$temporalSettings
  )
  covariateRef <- polarsToR(dataset$get_feature_info()$data_reference)
  covariateRef <- covariateRef[order(covariateRef$columnId), , drop = FALSE]
  list(
    dataMatrix = deepData(dataset),
    labels = trainData$labels,
    covariateRef = covariateRef
  )
}

# The prepared data: the PyTorch dataset and the rows of it in use.
# PatientLevelPrediction selects the rows of each fold with `[`.
deepData <- function(dataset, rows = NULL) {
  structure(list(dataset = dataset, rows = rows), class = "deepData")
}

#' @export
`[.deepData` <- function(x, i, j, ..., drop = FALSE) {
  rows <- x$rows %||% seq_len(reticulate::py_len(x$dataset))
  if (is.logical(i)) {
    i <- which(i)
  }
  deepData(x$dataset, rows[i])
}

#' @export
length.deepData <- function(x) {
  length(x$rows %||% seq_len(reticulate::py_len(x$dataset)))
}

# The rows in use as a PyTorch dataset
torchDataset <- function(data) {
  if (is.null(data$rows)) {
    return(data$dataset)
  }
  # -1 for Python's 0-based indexing; a list, because reticulate gives a
  # single index as a number, which Subset can't take
  torch$utils$data$Subset(data$dataset, indices = as.list(as.integer(data$rows - 1)))
}

#' Fit a Deep Learning Model for One Set of Hyperparameters
#'
#' The `train` hook of the package's models for `PatientLevelPrediction`. It
#' holds out part of the rows, stratified by outcome, to choose the best epoch
#' and to stop early, and fits on the rest.
#'
#' @param dataMatrix The prepared data, or some of its rows.
#' @param labels The labels of those rows.
#' @param hyperParameters A named list with one value per hyperparameter.
#' @param settings The `settings` of the model settings.
#'
#' @return The fitted Python `Estimator` object (`python.builtin.object`) for
#'   the candidate hyperparameters.
#' @keywords internal
#' @export
trainDeepEstimator <- function(dataMatrix, labels, hyperParameters, settings) {
  parameters <- estimatorParameters(
    hyperParameters,
    settings,
    featureInfo = dataMatrix$dataset$get_feature_info()
  )
  holdout <- holdoutRows(
    labels$outcomeCount,
    fraction = parameters$estimatorSettings$holdoutFraction %||% 0.1,
    seed = parameters$estimatorSettings$seed
  )
  estimator <- tryCatch(
    fitEstimatorOnRows(
      parameters,
      fitData = torchDataset(dataMatrix[!holdout]),
      holdoutData = torchDataset(dataMatrix[holdout])
    ),
    error = function(e) {
      if (!isOutOfMemoryError(e)) {
        stop(e)
      }
      NULL
    }
  )
  if (is.null(estimator)) {
    # outside the handler nothing refers to the error any more, so the
    # failed candidate's model, optimizer and batch can be freed
    releaseFailedTrial()
    PatientLevelPrediction::stopCandidate("out of memory")
  }
  estimator
}

fitEstimatorOnRows <- function(parameters, fitData, holdoutData) {
  if (isTRUE(parameters$estimatorSettings$findLR)) {
    # search on the rows the model is fitted on, so the held-out outcomes
    # stay unused
    lr <- getLR(parameters, fitData)
    ParallelLogger::logInfo(paste0("Auto learning rate selected as: ", lr))
    parameters$estimatorSettings$learningRate <- lr
    parameters$estimatorSettings$findLR <- FALSE
  }
  estimator <- createEstimator(parameters)
  .importPythonModule("Estimator")$fit_estimator(
    estimator, fitData, holdoutData
  )
  estimator
}

# Rows held out to choose the best epoch and to stop early: the given fraction
# of the patients with and of those without the outcome. Each outcome with at
# least two patients is in both parts, because the AUC needs both outcomes.
holdoutRows <- function(outcomes, fraction, seed) {
  sampleHoldout <- function() {
    holdout <- logical(length(outcomes))
    for (outcome in sort(unique(outcomes))) {
      rows <- which(outcomes == outcome)
      size <- if (length(rows) < 2) {
        0L
      } else {
        min(length(rows) - 1L, max(1L, as.integer(round(length(rows) * fraction))))
      }
      holdout[rows[sample.int(length(rows), size)]] <- TRUE
    }
    if (!any(holdout)) {
      holdout[sample.int(length(outcomes), 1)] <- TRUE
    }
    holdout
  }
  holdout <- if (is.null(seed)) {
    sampleHoldout()
  } else {
    withr::with_seed(seed, sampleHoldout())
  }
  if (all(holdout)) {
    stop("The training data is too small to hold out rows for early stopping")
  }
  holdout
}

# The model parameters and estimator settings of one candidate. Its names that
# start with "estimator." are estimator settings, the others model parameters.
estimatorParameters <- function(hyperParameters, settings, featureInfo = NULL) {
  isEstimatorSetting <- startsWith(names(hyperParameters), "estimator.")
  modelParameters <- completeModelParameters(
    hyperParameters[!isEstimatorSetting]
  )
  modelParameters$modelType <- settings$modelClass
  modelParameters$feature_info <- featureInfo
  estimatorSettings <- fillEstimatorSettings(
    settings$estimatorSettings,
    names(hyperParameters)[isEstimatorSetting],
    hyperParameters
  )
  temporalSettings <- temporalDatasetSettings(settings$temporalSettings)
  if (!is.null(temporalSettings)) {
    estimatorSettings$temporalSettings <- temporalSettings
  }
  list(
    modelParameters = modelParameters,
    estimatorSettings = estimatorSettings
  )
}

# Dataset-level temporal preprocessing keys persisted alongside the model
temporalDatasetSettings <- function(temporalSettings) {
  if (is.null(temporalSettings)) {
    return(NULL)
  }
  keep <- intersect(
    c("maxSequenceLength", "truncation", "timeTokens"),
    names(temporalSettings)
  )
  if (length(keep) == 0) {
    return(NULL)
  }
  temporalSettings[keep]
}

# Model parameters that depend on others in the same candidate
completeModelParameters <- function(modelParameters) {
  if (!is.null(modelParameters$dimHiddenRatio)) {
    modelParameters$dimHidden <- round(
      modelParameters$dimToken * modelParameters$dimHiddenRatio,
      digits = 0
    )
    modelParameters$dimHiddenRatio <- NULL
  }
  if (identical(modelParameters$tokenAggregation, "auto")) {
    modelParameters$tokenAggregation <-
      if (isTRUE(modelParameters$paperMode)) "sum" else "mean"
  }
  if (identical(modelParameters$featureScaleMode, "auto")) {
    modelParameters$featureScaleMode <- "scalar"
  }
  modelParameters
}

# Model files stored inside a saved plpModel's model/ directory: v1 format
# (metadata.json + weights.pt) or legacy 2.x checkpoint (DeepEstimatorModel.pt).
modelArtifactFiles <- function(modelDir) {
  metadata <- file.path(modelDir, "metadata.json")
  if (file.exists(metadata)) {
    weights <- file.path(modelDir, "weights.pt")
    if (!file.exists(weights)) {
      stop(
        "Model directory has metadata.json but is missing weights.pt: ",
        modelDir
      )
    }
    return(c(metadata, weights))
  }
  legacy <- file.path(modelDir, "DeepEstimatorModel.pt")
  if (file.exists(legacy)) {
    return(legacy)
  }
  character(0)
}

#' Save and Load Deep Learning Models
#'
#' The save handler of the package's models for `PatientLevelPrediction`.
#' `savePlpModel()` writes the fitted model to a folder `model` in the model
#' folder, and `loadPlpModel()` gives the path of that folder, which
#' [predictDeepEstimator()] reads.
#'
#' @return A named list with `fileName` (`"model"`), `save` (function writing
#'   the model artifacts to disk), and `load` (function returning the model
#'   directory path).
#' @keywords internal
#' @export
saveLoadDeepEstimator <- function() {
  knownFiles <- c("metadata.json", "weights.pt", "DeepEstimatorModel.pt")
  list(
    fileName = "model",
    save = function(model, file) {
      dir.create(file, recursive = TRUE, showWarnings = FALSE)
      if (is.character(model)) {
        # a loaded model is the path of its folder
        src <- normalizePath(model, mustWork = TRUE)
        dst <- normalizePath(file, mustWork = TRUE)
        if (!identical(src, dst)) {
          artifacts <- modelArtifactFiles(src)
          if (length(artifacts) == 0) {
            stop("No recognized model files found in ", src)
          }
          stale <- file.path(dst, knownFiles)
          unlink(stale[file.exists(stale)])
          copied <- file.copy(
            artifacts,
            dst,
            overwrite = TRUE,
            copy.date = FALSE
          )
          if (!all(copied)) {
            stop("Failed to copy saved model files to ", dst)
          }
        }
      } else {
        stale <- file.path(file, knownFiles)
        unlink(stale[file.exists(stale)])
        model$save(file)
      }
      invisible(file)
    },
    load = function(file) file
  )
}
