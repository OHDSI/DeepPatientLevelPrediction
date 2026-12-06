# Create Multilayer Perceptron Settings

Creates model and hyperparameter-search settings for a multilayer
perceptron.

## Usage

``` r
setMultiLayerPerceptron(
  numLayers = 3,
  sizeHidden = 256,
  dropout = 0.1,
  sizeEmbedding = 256,
  estimatorSettings = setEstimator(learningRate = "auto", weightDecay = 1e-06, batchSize
    = 1024, epochs = 50, device = "cpu"),
  hyperParamSearch = NULL,
  randomSample = NULL,
  randomSampleSeed = NULL
)
```

## Arguments

- numLayers:

  Number of hidden layers.

- sizeHidden:

  Number of units in each hidden layer.

- dropout:

  Dropout probability.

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

The defaults define one model. To search hyperparameters, give several
values; `PatientLevelPrediction` searches them as its hyperparameter
settings say. The example shows the search space that the package used
to search by default.

## Examples

``` r
# one model, with the default hyperparameters
mlpSettings <- setMultiLayerPerceptron()

# a search space of 1,792 combinations
mlpSearch <- setMultiLayerPerceptron(
  numLayers = 1:8,
  sizeHidden = 2^(6:9),
  dropout = seq(0, 0.3, 0.05),
  sizeEmbedding = 2^(6:9),
  estimatorSettings = setEstimator(
    learningRate = "auto",
    weightDecay = c(1e-6, 1e-3),
    batchSize = 1024,
    epochs = 30
  )
)
#> Warning: These settings define 1,792 hyperparameter combinations. PatientLevelPrediction's default grid search fits every one of them; for a random search use `hyperparameterSettings = PatientLevelPrediction::createHyperparameterSettings(search = "random", sampleSize = )` in `runPlp()`.
# fit a random search of 100 of its combinations with
# PatientLevelPrediction::runPlp(..., hyperparameterSettings =
#   PatientLevelPrediction::createHyperparameterSettings(
#     search = "random", sampleSize = 100, randomSeed = 42
#   ))
```
