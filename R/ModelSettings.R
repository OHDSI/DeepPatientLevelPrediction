# @file ModelSettings.R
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

# Builds the modelSettings of every model in PatientLevelPrediction's layout:
# `param` defines the hyperparameter values, from which PatientLevelPrediction
# draws the candidates as its hyperparameter settings say, and `settings` holds
# the model's settings and the hooks that PatientLevelPrediction calls.
#
# paramGrid holds the model's hyperparameters; estimator settings with several
# values are added as hyperparameters named "estimator.<setting>". The other
# settings, such as the temporal settings, go into `settings`.
createDeepModelSettings <- function(modelClass,
                                    paramGrid,
                                    estimatorSettings,
                                    hyperParamSearch = NULL,
                                    randomSample = NULL,
                                    randomSampleSeed = NULL,
                                    settings = list()) {
  param <- c(paramGrid, estimatorSettings$paramsToTune)
  param <- applyDeprecatedSearch(
    param, hyperParamSearch, randomSample, randomSampleSeed
  )
  if (!is.null(names(param))) {
    warnLargeGrid(param)
  }

  settings <- c(
    list(
      modelName = modelClass,
      modelType = "binary",
      modelClass = modelClass,
      seed = estimatorSettings$seed,
      estimatorSettings = estimatorSettings
    ),
    settings,
    list(
      prepareData = "DeepPatientLevelPrediction::prepareDeepData",
      train = "DeepPatientLevelPrediction::trainDeepEstimator",
      predict = "DeepPatientLevelPrediction::predictDeepEstimator",
      saveType = "DeepPatientLevelPrediction::saveLoadDeepEstimator",
      # an interrupted search resumes where it stopped, for the same data and
      # settings
      resumeSearch = TRUE,
      fingerprint = "DeepPatientLevelPrediction::fingerprintDeepData"
    )
  )
  structure(list(param = param, settings = settings), class = "modelSettings")
}

# hyperParamSearch, randomSample and randomSampleSeed set the search before
# PatientLevelPrediction's hyperparameter settings did. A random search given
# with them is still drawn here, and PatientLevelPrediction's grid search then
# fits exactly the drawn candidates.
applyDeprecatedSearch <- function(param,
                                  hyperParamSearch,
                                  randomSample,
                                  randomSampleSeed) {
  if (is.null(hyperParamSearch) && is.null(randomSample) &&
    is.null(randomSampleSeed)) {
    return(param)
  }
  warning(
    "`hyperParamSearch`, `randomSample` and `randomSampleSeed` are deprecated. ",
    "Set the search with `hyperparameterSettings = ",
    "PatientLevelPrediction::createHyperparameterSettings()` in `runPlp()`, ",
    "for example `search = \"random\", sampleSize = 100`.",
    call. = FALSE
  )
  hyperParamSearch <- hyperParamSearch %||%
    if (is.null(randomSample)) "grid" else "random"
  checkIsClass(hyperParamSearch, "character")
  checkInStringVector(hyperParamSearch, c("random", "grid"))
  randomSample <- randomSample %||% 100
  checkIsClass(randomSample, c("numeric", "integer"))
  checkHigherEqual(randomSample, 1)
  checkIsClass(randomSampleSeed, c("numeric", "integer", "NULL"))
  if (hyperParamSearch == "grid") {
    return(param)
  }
  candidates <- PatientLevelPrediction::listCartesian(param)
  # asking for more samples than there are combinations runs each once
  randomSample <- min(randomSample, length(candidates))
  suppressWarnings(withr::with_seed(randomSampleSeed, {
    candidates <- candidates[sample(length(candidates), randomSample)]
  }))
  candidates
}

# PatientLevelPrediction's default search fits every combination, which for a
# deep model with several values for many hyperparameters takes very long.
warnLargeGrid <- function(param, limit = 1000) {
  combinations <- prod(lengths(param))
  if (combinations > limit) {
    warning(
      "These settings define ", format(combinations, big.mark = ","),
      " hyperparameter combinations. PatientLevelPrediction's default grid ",
      "search fits every one of them; for a random search use ",
      "`hyperparameterSettings = PatientLevelPrediction::",
      "createHyperparameterSettings(search = \"random\", sampleSize = )` in ",
      "`runPlp()`.",
      call. = FALSE
    )
  }
  invisible(combinations)
}
