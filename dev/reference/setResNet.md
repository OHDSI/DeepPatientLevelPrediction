# Create ResNet Settings

Creates model and hyperparameter-search settings for a residual network.

## Usage

``` r
setResNet(
  numLayers = 6,
  sizeHidden = 512,
  hiddenFactor = 2,
  residualDropout = 0.1,
  hiddenDropout = 0.4,
  sizeEmbedding = 256,
  estimatorSettings = setEstimator(learningRate = "auto", weightDecay = 1e-06, device =
    "cpu", batchSize = 1024, epochs = 50, seed = NULL),
  hyperParamSearch = NULL,
  randomSample = NULL,
  randomSampleSeed = NULL
)
```

## Arguments

- numLayers:

  Number of residual layers.

- sizeHidden:

  Width of the hidden representation.

- hiddenFactor:

  Multiplier controlling the inner width of each residual layer.

- residualDropout:

  Dropout probability after the final linear operation in each residual
  layer.

- hiddenDropout:

  Dropout probability after the first linear operation in each residual
  layer.

- sizeEmbedding:

  Embedding dimension.

- estimatorSettings:

  Estimator settings created by
  [`setEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setEstimator.md).

- hyperParamSearch, randomSample, randomSampleSeed:

  Deprecated. Set the search with
  `hyperparameterSettings = PatientLevelPrediction::createHyperparameterSettings()`
  in `runPlp()`. A random search given with these is still drawn from
  the combinations when the settings are created.

## Value

A `modelSettings` object for use with `PatientLevelPrediction`.

## Details

The architecture is based on [Gorishniy et al.
(2021)](https://arxiv.org/abs/2106.11959).

The defaults define one model, selected for patient-level prediction
tasks. To search hyperparameters, give several values;
`PatientLevelPrediction` searches them as its hyperparameter settings
say. The example shows the search space that the package used to search
by default.

## Examples

``` r
# one model, with the default hyperparameters
resnetSettings <- setResNet()

# a search space of 154,880 combinations
resnetSearch <- setResNet(
  numLayers = 1:8,
  sizeHidden = 2^(6:10),
  hiddenFactor = 1:4,
  residualDropout = seq(0, 0.5, 0.05),
  hiddenDropout = seq(0, 0.5, 0.05),
  sizeEmbedding = 2^(6:9),
  estimatorSettings = setEstimator(
    learningRate = "auto",
    weightDecay = c(1e-6, 1e-3),
    batchSize = 1024,
    epochs = 30
  )
)
#> Warning: These settings define 154,880 hyperparameter combinations. PatientLevelPrediction's default grid search fits every one of them; for a random search use `hyperparameterSettings = PatientLevelPrediction::createHyperparameterSettings(search = "random", sampleSize = )` in `runPlp()`.
# fit a random search of 100 of its combinations with
# PatientLevelPrediction::runPlp(..., hyperparameterSettings =
#   PatientLevelPrediction::createHyperparameterSettings(
#     search = "random", sampleSize = 100, randomSeed = 42
#   ))
```
