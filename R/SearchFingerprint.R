# @file SearchFingerprint.R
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

#' Fingerprint the Data and Settings of a Hyperparameter Search
#'
#' The `fingerprint` hook of the package's models for `PatientLevelPrediction`,
#' which resumes an interrupted hyperparameter search only when the data and
#' the settings are the same. `PatientLevelPrediction` can't fingerprint the
#' PyTorch dataset or the settings' Python objects and delayed settings
#' itself, so this describes them as plain data.
#'
#' The device is left out, because it changes where a model is trained, not
#' what is trained, and so is a seed that was drawn because none was given.
#' Embedding and fine-tuning files are identified by their contents, since a
#' path can hold new weights or embeddings in a later run.
#'
#' @param dataMatrix The data that [prepareDeepData()] prepared.
#' @param labels The labels of the training data.
#' @param settings The `settings` of the model settings.
#'
#' @return A named list of plain data with three elements: `data` (a character
#'   digest of the processed tensors and feature mapping), `settings` (the
#'   normalized model and estimator settings), and `files` (character vector of
#'   content hashes for external embedding or fine-tuning files).
#' @keywords internal
#' @export
fingerprintDeepData <- function(dataMatrix, labels, settings) {
  estimatorSettings <- settings$estimatorSettings
  # a seed drawn because none was given should not block resuming a search
  if (identical(estimatorSettings$seed, attr(estimatorSettings, "generatedSeed"))) {
    estimatorSettings$seed <- NULL
    settings$seed <- NULL
  }
  estimatorSettings$device <- NULL
  estimatorSettings$verbose <- NULL
  settings$estimatorSettings <- estimatorSettings
  list(
    data = as.character(dataMatrix$dataset$fingerprint()),
    settings = normalizeForFingerprint(settings),
    files = describeInputFiles(estimatorSettings)
  )
}

# Files read during training, identified by their contents
describeInputFiles <- function(estimatorSettings) {
  rawPaths <- c(
    estimatorSettings$finetuneModelPath,
    estimatorSettings$initStrategy$embeddingFile
  )
  paths <- unlist(lapply(rawPaths, function(path) {
    if (dir.exists(path)) {
      artifacts <- modelArtifactFiles(path)
      if (length(artifacts) > 0) artifacts else path
    } else {
      path
    }
  }), use.names = FALSE)
  if (length(paths) == 0) {
    return(character(0))
  }
  vapply(
    paths,
    function(path) {
      if (file.exists(path) && !dir.exists(path)) {
        rlang::hash_file(path)
      } else {
        NA_character_
      }
    },
    character(1),
    USE.NAMES = FALSE
  )
}

# Settings as plain data: delayed settings by their value, Python objects by
# their description and functions by their code. Values that R closures or
# Python callables capture are not part of the description.
normalizeForFingerprint <- function(x) {
  if (inherits(x, "python.builtin.object")) {
    return(describePythonObject(x))
  }
  if (inherits(x, "delayed")) {
    return(normalizeForFingerprint(x()))
  }
  if (is.function(x)) {
    return(deparse(x, control = NULL))
  }
  if (is.list(x)) {
    return(lapply(unclass(x), normalizeForFingerprint))
  }
  if (is.atomic(x)) {
    # attributes such as a generated seed are not part of the value
    return(c(x))
  }
  x
}

describePythonObject <- function(x) {
  builtins <- reticulate::import_builtins(convert = FALSE)
  description <- as.character(builtins$repr(x))
  if (!reticulate::import("inspect")$isclass(x) &&
    reticulate::py_has_attr(x, "__dict__")) {
    description <- c(description, as.character(builtins$repr(builtins$vars(x))))
  }
  gsub(" at 0x[0-9a-fA-F]+", "", description)
}
