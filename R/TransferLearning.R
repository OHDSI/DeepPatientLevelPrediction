# @file TransferLearning.R
#
# Copyright 2023 Observational Health Data Sciences and Informatics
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

#' Create Fine-Tuning Settings
#'
#' Creates settings for fine-tuning a previously fitted deep learning model.
#'
#' @name setFinetuner
#' @param modelPath Path to an existing saved `plpModel` directory.
#' @param estimatorSettings Estimator settings created by [setEstimator()].
#'
#' @return A `modelSettings` S3 list for use with `PatientLevelPrediction`,
#'   containing `param` (the source model path and any tuned estimator
#'   settings) and `settings` (the source model class, fine-tuning
#'   `estimatorSettings`, optional `temporalSettings`, and interface hooks).
#'
#' @examplesIf reticulate::py_available(initialize = FALSE) && reticulate::py_module_available("torch") && rlang::is_installed("FeatureExtraction")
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
#'     testFraction = 0, trainFraction = 1, nfold = 2, splitSeed = 42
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
#' # Save a real fitted model before creating settings for a new training task.
#' modelPath <- file.path(analysisPath, "savedModel")
#' PatientLevelPrediction::savePlpModel(model, modelPath)
#' finetuneSettings <- setFinetuner(
#'   modelPath = modelPath,
#'   estimatorSettings = setEstimator(
#'     learningRate = 0.001, batchSize = 64, epochs = 1, seed = 42
#'   )
#' )
#' finetuneSettings$settings$modelClass
#'
#' # Clean up this example's files. In real use, keep modelPath until
#' # fine-tuning finishes: finetuneSettings refers to the saved model files.
#' Andromeda::close(splitData$Train$covariateData)
#' Andromeda::close(plpData$covariateData)
#' unlink(analysisPath, recursive = TRUE)
#' @export
setFinetuner <- function(modelPath,
                         estimatorSettings = setEstimator()) {

  if (!dir.exists(modelPath)) {
    stop(paste0("supplied modelPath does not exist, you supplied: modelPath = ",
                modelPath))
  }
  modelDir <- file.path(modelPath, "model")
  if (!dir.exists(modelDir)) {
    stop(paste0("supplied modelPath does not contain a model directory, you supplied: modelPath = ",
                modelPath))
  }
  if (length(modelArtifactFiles(modelDir)) == 0) {
    stop(paste0("supplied modelPath does not contain a model file, you supplied: modelPath = ",
                modelPath))
  }

  plpModel <- PatientLevelPrediction::loadPlpModel(modelPath)
  estimatorSettings$finetuneModelPath <- normalizePath(plpModel$model)

  metadataPath <- file.path(plpModel$model, "metadata.json")
  if (file.exists(metadataPath)) {
    metadata <- jsonlite::fromJSON(metadataPath, simplifyVector = FALSE)
    modelClass <- metadata$model_class
    temporalSettings <- if (!is.null(metadata$temporal_settings)) {
      snakeCaseToCamelCaseNames(metadata$temporal_settings)
    }
  } else {
    # models saved before the settings were in PatientLevelPrediction's layout
    # name their class in modelType
    modelClass <- plpModel$modelDesign$modelSettings$settings$modelClass %||%
      plpModel$modelDesign$modelSettings$modelType
    temporalSettings <- temporalDatasetSettings(
      plpModel$modelDesign$modelSettings$settings$temporalSettings %||%
        attr(plpModel$modelDesign$modelSettings$param, "temporalSettings")
    )
  }

  estimatorSettings$initStrategy <- list(name = "finetune")

  extraSettings <- list(sourceModelPath = normalizePath(modelPath))
  if (!is.null(temporalSettings)) {
    extraSettings$temporalSettings <- temporalSettings
  }
  createDeepModelSettings(
    modelClass = modelClass,
    paramGrid = list(modelPath = modelPath),
    estimatorSettings = estimatorSettings,
    # the fine-tuned model keeps the columns of the model it starts from
    settings = extraSettings
  )
}
