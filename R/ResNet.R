# @file ResNet.R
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

#' Create ResNet Settings
#'
#' Creates model and hyperparameter-search settings for a residual network.
#'
#' @details
#' The defaults define one model, selected for patient-level prediction tasks.
#' To search hyperparameters, give several values; `PatientLevelPrediction`
#' searches them according to its `hyperparameterSettings`.
#'
#' @references
#' Gorishniy Y, Rubachev I, Khrulkov V, Babenko A (2021). Revisiting Deep
#' Learning Models for Tabular Data. \doi{10.48550/arXiv.2106.11959}.
#'
#' @param numLayers Number of residual layers.
#' @param sizeHidden Width of the hidden representation.
#' @param hiddenFactor Multiplier controlling the inner width of each residual
#'   layer.
#' @param residualDropout Dropout probability after the final linear operation
#'   in each residual layer.
#' @param hiddenDropout Dropout probability after the first linear operation in
#'   each residual layer.
#' @param sizeEmbedding Embedding dimension.
#' @param estimatorSettings Estimator settings created by [setEstimator()].
#'
#' @return A `modelSettings` S3 list for use with `PatientLevelPrediction`,
#'   containing `param` (the hyperparameter grid) and `settings` (the model
#'   class, estimator settings, and `PatientLevelPrediction` interface hooks).
#'
#' @examples
#' # one model, with the default hyperparameters
#' resnetSettings <- setResNet()
#'
#' # a hyperparameter search space (use random search in runPlp() for larger grids)
#' resnetSearch <- setResNet(
#'   numLayers = c(2, 4, 6),
#'   sizeHidden = c(128, 256, 512),
#'   hiddenFactor = c(1, 2),
#'   residualDropout = c(0.1, 0.2),
#'   hiddenDropout = c(0.2, 0.4),
#'   sizeEmbedding = c(128, 256),
#'   estimatorSettings = setEstimator(
#'     learningRate = "auto",
#'     weightDecay = c(1e-6, 1e-3),
#'     batchSize = 1024,
#'     epochs = 30
#'   )
#' )
#' # fit a random search of its combinations with
#' # PatientLevelPrediction::runPlp(..., hyperparameterSettings =
#' #   PatientLevelPrediction::createHyperparameterSettings(
#' #     search = "random", sampleSize = 50, randomSeed = 42
#' #   ))
#' @export
setResNet <- function(numLayers = 6,
                      sizeHidden = 512,
                      hiddenFactor = 2,
                      residualDropout = 0.1,
                      hiddenDropout = 0.4,
                      sizeEmbedding = 256,
                      estimatorSettings =
                        setEstimator(
                          learningRate = "auto",
                          weightDecay = 1e-6,
                          device = "cpu",
                          batchSize = 1024,
                          epochs = 50,
                          seed = NULL
                        )) {
  checkIsClass(numLayers, c("integer", "numeric"))
  checkHigherEqual(numLayers, 1)

  checkIsClass(sizeHidden, c("integer", "numeric"))
  checkHigherEqual(sizeHidden, 1)

  checkIsClass(residualDropout, "numeric")
  checkHigherEqual(residualDropout, 0)
  checkLower(residualDropout, 1)

  checkIsClass(hiddenDropout, "numeric")
  checkHigherEqual(hiddenDropout, 0)
  checkLower(hiddenDropout, 1)

  checkIsClass(sizeEmbedding, c("integer", "numeric"))
  checkHigherEqual(sizeEmbedding, 1)

  paramGrid <- list(
    numLayers = numLayers,
    sizeHidden = sizeHidden,
    hiddenFactor = hiddenFactor,
    residualDropout = residualDropout,
    hiddenDropout = hiddenDropout,
    sizeEmbedding = sizeEmbedding
  )

  createDeepModelSettings(
    modelClass = "ResNet",
    paramGrid = paramGrid,
    estimatorSettings = estimatorSettings
  )
}
