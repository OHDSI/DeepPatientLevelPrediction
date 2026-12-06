# @file Estimator.R
#
# Copyright 2022 Observational Health Data Sciences and Informatics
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

#' Create Estimator Settings
#'
#' Creates settings controlling optimization, model fitting, and model
#' selection for a deep learning estimator.
#'
#' @name setEstimator
#' @param learningRate Learning rate, or `"auto"` to use the learning-rate
#'   finder.
#' @param weightDecay Weight-decay value.
#' @param batchSize Number of observations per batch.
#' @param epochs Maximum number of training epochs.
#' @param device Device on which to train. This can be a string or a function
#'   evaluated when training begins.
#' @param optimizer PyTorch optimizer constructor. Evaluation is delayed until
#'   training begins.
#' @param scheduler A list containing the learning-rate scheduler constructor
#'   in `fun` and its arguments in `params`. Evaluation is delayed until
#'   training begins.
#' @param criterion PyTorch loss constructor. Evaluation is delayed until
#'   training begins.
#' @param earlyStopping Early-stopping settings: a list with
#'   `useEarlyStopping` and the `params` `patience`, `delta` and `min_epochs`.
#'   `NULL` or `useEarlyStopping = FALSE` disable early stopping.
#' @param compile Whether to compile the PyTorch model before training.
#' @param metric Either `"auc"`, `"loss"`, or a list defining a custom metric.
#'   A custom metric list must contain `fun`, `mode`, and `name`.
#' @param accumulationSteps Number of batches over which to accumulate
#'   gradients, or a function evaluated when training begins.
#' @param seed Random seed used to initialize the model. A seed is generated
#'   when this is `NULL`.
#' @param trainValidationSplit Deprecated. To score each hyperparameter
#'   candidate on one validation fold instead of cross-validating it, use
#'   `PatientLevelPrediction::createHyperparameterSettings(validation =
#'   "trainValidation")` in `runPlp()`.
#' @param initOutputBias Whether to start the bias of the output layer at the
#'   log-odds of the outcome rate in the training data, so that the first
#'   predictions match the outcome rate instead of 50%. Without it, models for
#'   rare outcomes spend their first epochs lowering all predictions, and early
#'   stopping can end training before they learn to rank patients. It applies to
#'   models whose output is a single logit from a linear `head` layer and is
#'   not used during the learning-rate search.
#' @param gradClipNorm The largest norm the gradients may have at each
#'   optimizer step, or `NULL` to leave them as they are. Larger gradients are
#'   scaled down to this norm, which keeps a few extreme batches from
#'   destabilizing training. The loss is summed over the patients of a batch, so
#'   the gradient norm grows with the batch size. Several values are tuned as
#'   hyperparameters.
#' @param deterministic Whether PyTorch may only use deterministic algorithms,
#'   so that training with the same seed and data gives the same model each
#'   time. This matters mostly on a GPU, and makes training slower. Operations
#'   that have no deterministic version give a warning.
#' @param holdoutFraction The fraction of the training data held out, stratified
#'   by outcome, to choose the best epoch and to stop early. Each fit, in the
#'   hyperparameter search and of the final model, holds out its own rows and
#'   is trained on the rest.
#'
#' @return A list of estimator settings used by the model-setting functions.
#'
#' @examples
#' estimatorSettings <- setEstimator(
#'   learningRate = 0.001,
#'   batchSize = 128,
#'   epochs = 10,
#'   seed = 42
#' )
#' estimatorSettings$batchSize
#' @export
setEstimator <- function(
    learningRate = "auto",
    weightDecay = 0.0,
    batchSize = 512,
    epochs = 30,
    device = "cpu",
    optimizer = torch$optim$AdamW,
    scheduler = list(
      fun = torch$optim$lr_scheduler$ReduceLROnPlateau,
      params = list(patience = 1)
    ),
    criterion = torch$nn$BCEWithLogitsLoss,
    earlyStopping = list(
      useEarlyStopping = TRUE,
      params = list(patience = 4)
    ),
    compile = FALSE,
    metric = "auc",
    accumulationSteps = NULL,
    seed = NULL,
    trainValidationSplit = NULL,
    initOutputBias = TRUE,
    gradClipNorm = NULL,
    deterministic = FALSE,
    holdoutFraction = 0.1) {
  checkIsClass(learningRate, c("numeric", "character"))
  if (inherits(learningRate, "character") && learningRate != "auto") {
    stop(paste0(
      'Learning rate should be either a numeric or "auto", you provided: ',
      learningRate
    ))
  }
  checkIsClass(weightDecay, "numeric")
  checkHigherEqual(weightDecay, 0.0)
  checkIsClass(batchSize, c("numeric", "integer"))
  checkHigher(batchSize, 0)
  checkIsClass(epochs, c("numeric", "integer"))
  checkHigher(epochs, 0)
  checkIsClass(earlyStopping, c("list", "NULL"))
  checkIsClass(compile, "logical")
  checkIsClass(metric, c("character", "list"))
  checkIsClass(seed, c("numeric", "integer", "NULL"))
  if (!is.null(trainValidationSplit)) {
    warning(
      "`trainValidationSplit` is deprecated and ignored. To score each ",
      "hyperparameter candidate on one validation fold, use ",
      "`hyperparameterSettings = PatientLevelPrediction::",
      "createHyperparameterSettings(validation = \"trainValidation\")` in ",
      "`runPlp()`.",
      call. = FALSE
    )
  }
  checkIsClass(holdoutFraction, "numeric")
  if (length(holdoutFraction) != 1 || !is.finite(holdoutFraction) ||
    holdoutFraction <= 0 || holdoutFraction >= 1) {
    stop("holdoutFraction must be a number between 0 and 1")
  }
  checkIsClass(initOutputBias, "logical")
  checkIsClass(gradClipNorm, c("numeric", "integer", "NULL"))
  if (!is.null(gradClipNorm) && !all(is.finite(gradClipNorm) & gradClipNorm > 0)) {
    stop("gradClipNorm must be NULL or positive numbers")
  }
  checkIsClass(deterministic, "logical")
  if (length(deterministic) != 1 || is.na(deterministic)) {
    stop("deterministic must be TRUE or FALSE")
  }
  if (!is.null(accumulationSteps) && !is.function(accumulationSteps)) {
    checkHigher(accumulationSteps, 0)
    checkIsClass(accumulationSteps, c("numeric", "integer"))
    if (batchSize %% accumulationSteps != 0) {
      stop("Batch size should be divisible by accumulation steps")
    }
  }

  if (length(learningRate) == 1 && learningRate == "auto") {
    findLR <- TRUE
  } else {
    findLR <- FALSE
  }
  generatedSeed <- NULL
  if (is.null(seed)) {
    seed <- as.integer(sample(1e5, 1))
    generatedSeed <- seed
  }
  estimatorSettings <- list(
    learningRate = learningRate,
    weightDecay = weightDecay,
    batchSize = batchSize,
    epochs = epochs,
    device = device,
    earlyStopping = earlyStopping,
    compile = compile,
    findLR = findLR,
    metric = metric,
    accumulationSteps = accumulationSteps,
    seed = seed[1],
    initOutputBias = initOutputBias,
    gradClipNorm = gradClipNorm,
    deterministic = deterministic,
    holdoutFraction = holdoutFraction
  )
  estimatorSettings$optimizer <- delaySetting(rlang::enquo(optimizer))
  estimatorSettings$criterion <- delaySetting(rlang::enquo(criterion))
  estimatorSettings$scheduler <- delaySetting(rlang::enquo(scheduler))

  if (is.function(device)) {
    class(estimatorSettings$device) <- c(
      "delayed",
      class(estimatorSettings$device)
    )
  }
  if (is.function(accumulationSteps)) {
    class(estimatorSettings$accumulationSteps) <- c(
      "delayed",
      class(estimatorSettings$accumulationSteps)
    )
  }

  estimatorSettings$paramsToTune <- extractParamsToTune(estimatorSettings)
  attr(estimatorSettings, "generatedSeed") <- generatedSeed
  return(estimatorSettings)
}

# Settings that refer to Python objects, such as torch's optimizers, stay
# unevaluated until a model is fitted, so creating settings doesn't load Python.
delaySetting <- function(quosure) {
  structure(function() rlang::eval_tidy(quosure), class = c("delayed", "function"))
}

# TRUE if a setting kept by delaySetting() was given as NULL. The expression is
# checked without evaluating it.
isDelayedNull <- function(setting) {
  quosure <- rlang::fn_env(setting)$quosure
  if (is.null(quosure)) {
    # settings created before delaySetting() existed
    return(is.null(setting()))
  }
  rlang::quo_is_null(quosure)
}

#' Fit a Deep Learning Estimator
#'
#' Deprecated: `PatientLevelPrediction` fits the package's models through its
#' model interface. Use `PatientLevelPrediction::fitPlp()`, or `runPlp()`.
#'
#' @param trainData A prepared training-data object produced by
#'   `PatientLevelPrediction`.
#' @param modelSettings A `modelSettings` object created by one of this
#'   package's model-setting functions.
#' @param analysisId Identifier for the analysis.
#' @param analysisPath Directory for the analysis.
#' @param hyperparameterSettings Hyperparameter settings from
#'   `PatientLevelPrediction::createHyperparameterSettings()`.
#' @param ... Unused.
#'
#' @return A `plpModel` object.
#' @keywords internal
#' @export
fitEstimator <- function(
    trainData,
    modelSettings,
    analysisId,
    analysisPath,
    hyperparameterSettings = NULL,
    ...) {
  warning(
    "`fitEstimator()` is deprecated. Use `PatientLevelPrediction::fitPlp()`.",
    call. = FALSE
  )
  PatientLevelPrediction::fitPlp(
    trainData = trainData,
    modelSettings = modelSettings,
    hyperparameterSettings = hyperparameterSettings %||%
      PatientLevelPrediction::createHyperparameterSettings(),
    analysisId = analysisId,
    analysisPath = analysisPath
  )
}

#' Predict with a Deep Learning Estimator
#'
#' Applies a fitted deep learning model to patient-level prediction data. This
#' is the `predict` hook of the package's models for `PatientLevelPrediction`,
#' which also predicts with saved models.
#'
#' @param plpModel A fitted `plpModel`, or during the hyperparameter search the
#'   Python estimator that [trainDeepEstimator()] returned.
#' @param data A `plpData` object, or during the hyperparameter search some
#'   rows of the data that [prepareDeepData()] prepared.
#' @param cohort A data frame containing the row identifiers to score.
#'
#' @return A data frame containing the input cohort columns and predicted
#'   values in the `value` column.
#'
#' @examplesIf rlang::is_installed("FeatureExtraction")
#' \dontrun{
#' # Requires FeatureExtraction and the package's Python dependencies,
#' # including PyTorch.
#' # See vignette("Installing") for setup instructions.
#' data("simulationProfile", package = "PatientLevelPrediction")
#' plpData <- PatientLevelPrediction::simulatePlpData(
#'   simulationProfile, n = 200, seed = 42
#' )
#' # Supply metadata omitted by simulatePlpData() for this bundled profile:
#' # gender, age, conditions, and drugs. Only age is continuous.
#' plpData$covariateData$analysisRef <- data.frame(
#'   analysisId = c(1, 2, 102, 402),
#'   isBinary = c("Y", "N", "Y", "Y"),
#'   missingMeansZero = c(NA, "Y", NA, NA)
#' )
#' population <- PatientLevelPrediction::createStudyPopulation(
#'   plpData,
#'   populationSettings = PatientLevelPrediction::createStudyPopulationSettings(
#'     riskWindowEnd = 90, minTimeAtRisk = 89
#'   )
#' )
#' splitData <- PatientLevelPrediction::splitData(
#'   plpData,
#'   population,
#'   splitSettings = PatientLevelPrediction::createDefaultSplitSetting(
#'     testFraction = 0.25, trainFraction = 0.75, nfold = 2, splitSeed = 42
#'   )
#' )
#'
#' # Keep this toy example small: one configuration, two folds, and one epoch.
#' # These settings demonstrate fitting, not meaningful predictive performance.
#' modelSettings <- setResNet(
#'   numLayers = 1,
#'   sizeHidden = 8,
#'   hiddenFactor = 1,
#'   residualDropout = 0,
#'   hiddenDropout = 0,
#'   sizeEmbedding = 8,
#'   estimatorSettings = setEstimator(
#'     learningRate = 0.001, batchSize = 64, epochs = 1, seed = 42
#'   )
#' )
#' analysisPath <- tempfile("deep-plp-example-")
#' dir.create(analysisPath)
#' model <- PatientLevelPrediction::fitPlp(
#'   trainData = splitData$Train,
#'   modelSettings = modelSettings,
#'   analysisId = 1,
#'   analysisPath = analysisPath
#' )
#'
#' # Score held-out test patients using only the fitted training model.
#' prediction <- predictDeepEstimator(
#'   plpModel = model,
#'   data = splitData$Test,
#'   cohort = splitData$Test$labels
#' )
#' head(prediction)
#'
#' # Clean up after inspecting predictions.
#' Andromeda::close(splitData$Test$covariateData)
#' Andromeda::close(splitData$Train$covariateData)
#' Andromeda::close(plpData$covariateData)
#' unlink(analysisPath, recursive = TRUE)
#' }
#'
#' @export
predictDeepEstimator <- function(plpModel, data, cohort) {
  if (!"plpModel" %in% class(plpModel)) {
    plpModel <- list(model = plpModel)
    attr(plpModel, "modelType") <- "binary"
  }
  if (inherits(data, "deepData")) {
    data <- torchDataset(data)
  }
  # models saved before the settings were in PatientLevelPrediction's layout
  # keep them in the model settings and in attributes of the parameter grid;
  # loadPlpModel() gives those models a `settings` list without them
  modelSettings <- plpModel$modelDesign$modelSettings
  settings <- list(
    estimatorSettings = modelSettings$settings$estimatorSettings %||%
      modelSettings$estimatorSettings,
    temporalSettings = modelSettings$settings$temporalSettings %||%
      attr(modelSettings$param, "temporalSettings")
  )

  predictor <- NULL
  temporalSettings <- settings$temporalSettings
  if (is.character(plpModel$model)) {
    path <- system.file("python", package = "DeepPatientLevelPrediction")
    device <- settings$estimatorSettings$device
    if (inherits(device, "delayed") || is.function(device)) {
      device <- device()
    }
    fallbackModelType <- modelSettings$settings$modelClass %||%
      modelSettings$modelType
    predictor <- reticulate::import_from_path("Predictor", path = path)$Predictor$load(
      plpModel$model,
      device = device,
      fallback_model_type = fallbackModelType
    )
    if (!isTRUE(predictor$is_legacy)) {
      temporalSettings <- predictor$temporal_settings
    }
  }

  if (!is.null(plpModel$covariateImportance)) {
    # this means that the model finished training since only in the end
    # covariateImportance is added
    mappedData <- PatientLevelPrediction::MapIds(
      data$covariateData,
      cohort = cohort,
      mapping = plpModel$covariateImportance %>%
        dplyr::select("columnId", "covariateId")
    )
    data <- createDataset(mappedData,
      plpModel = plpModel,
      temporalSettings = temporalSettings,
      numRows = nrow(cohort)
    )
  }

  # get predictions
  prediction <- cohort
  if (!is.null(predictor)) {
    predictions <- predictor$predict_proba(data)
  } else {
    predictions <- plpModel$model$predict_proba(data)
  }
  predictions <- as.numeric(predictions)
  if (length(predictions) != nrow(prediction)) {
    stop(paste0(
      "Got ", length(predictions), " predictions for ", nrow(prediction),
      " patients in the cohort"
    ))
  }
  prediction$value <- predictions
  attr(prediction, "metaData")$modelType <- attr(plpModel, "modelType")

  return(prediction)
}

# utility function to add instances of parameters to estimatorSettings
# during grid search
fillEstimatorSettings <- function(estimatorSettings, fitParams, paramSearch) {
  for (fp in fitParams) {
    components <- strsplit(fp, "[.]")[[1]]

    if (length(components) == 2) {
      estimatorSettings[[components[[2]]]] <- paramSearch[[fp]]
    } else {
      estimatorSettings[[components[[2]]]]$params[[components[[3]]]] <-
        paramSearch[[fp]]
    }
  }
  return(estimatorSettings)
}

# utility function to evaluate any expressions or call functions passed as
# settings
evalEstimatorSettings <- function(estimatorSettings) {
  for (set in names(estimatorSettings)) {
    if (inherits(estimatorSettings[[set]], "delayed")) {
      estimatorSettings[[set]] <- estimatorSettings[[set]]()
    }
  }
  estimatorSettings
}

createEstimator <- function(parameters) {
  path <- system.file("python", package = "DeepPatientLevelPrediction")
  model <- reticulate::import_from_path("Predictor", path = path)$resolve_model_class(
    parameters$modelParameters$modelType
  )

  estimator <- reticulate::import_from_path("Estimator", path = path)$Estimator

  parameters$modelParameters <- camelCaseToSnakeCaseNames(
    parameters$modelParameters
  )
  parameters$estimatorSettings <- camelCaseToSnakeCaseNames(
    parameters$estimatorSettings
  )
  # the options of an init strategy become keyword arguments in Python
  parameters$estimatorSettings$init_strategy <- snakeCaseNamesDeep(
    parameters$estimatorSettings$init_strategy
  )
  if (!is.null(parameters$estimatorSettings$temporal_settings)) {
    parameters$estimatorSettings$temporal_settings <- snakeCaseNamesDeep(
      parameters$estimatorSettings$temporal_settings
    )
  }
  parameters$estimatorSettings <- evalEstimatorSettings(
    parameters$estimatorSettings
  )
  parameters <- camelCaseToSnakeCaseNames(parameters)
  estimator <- estimator(
    model = model,
    parameters = parameters
  )
  return(estimator)
}

# torch 2.5 made torch.cuda.OutOfMemoryError an alias of torch.OutOfMemoryError,
# which is the class name that reticulate gives the R condition.
isOutOfMemoryError <- function(e) {
  inherits(e, c("torch.OutOfMemoryError", "torch.cuda.OutOfMemoryError"))
}

# The traceback of a Python error refers to the frames of the failed fit, and
# with them to its model, optimizer and batch. reticulate keeps the last error,
# so clear it before collecting garbage and emptying the CUDA cache.
releaseFailedTrial <- function() {
  reticulate::py_clear_last_error()
  invisible(gc())
  path <- system.file("python", package = "DeepPatientLevelPrediction")
  reticulate::import_from_path("gpu_memory_cleanup", path = path)$memory_cleanup()
  invisible(NULL)
}

extractParamsToTune <- function(estimatorSettings) {
  paramsToTune <- list()
  for (name in names(estimatorSettings)) {
    param <- estimatorSettings[[name]]
    if (length(param) > 1 && is.atomic(param)) {
      paramsToTune[[paste0("estimator.", name)]] <- param
    }
    if ("params" %in% names(param)) {
      for (name2 in names(param[["params"]])) {
        param2 <- param[["params"]][[name2]]
        if (length(param2) > 1) {
          paramsToTune[[paste0("estimator.", name, ".", name2)]] <- param2
        }
      }
    }
  }
  return(paramsToTune)
}
