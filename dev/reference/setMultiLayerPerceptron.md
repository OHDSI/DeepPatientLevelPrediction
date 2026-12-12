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
    = 1024, epochs = 50, device = "cpu")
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

## Value

A `modelSettings` S3 list for use with `PatientLevelPrediction`,
containing `param` (the hyperparameter grid) and `settings` (the model
class, estimator settings, and `PatientLevelPrediction` interface
hooks).

## Details

The defaults define one model. To search hyperparameters, give several
values; `PatientLevelPrediction` searches them according to its
`hyperparameterSettings`.

## Examples

``` r
# one model, with the default hyperparameters
mlpSettings <- setMultiLayerPerceptron()

# a hyperparameter search space (use random search in runPlp() for larger grids)
mlpSearch <- setMultiLayerPerceptron(
  numLayers = c(1, 3, 5),
  sizeHidden = c(128, 256, 512),
  dropout = c(0, 0.1, 0.2),
  sizeEmbedding = c(128, 256),
  estimatorSettings = setEstimator(
    learningRate = "auto",
    weightDecay = c(1e-6, 1e-3),
    batchSize = 1024,
    epochs = 30
  )
)
# fit a random search of its combinations with
# PatientLevelPrediction::runPlp(..., hyperparameterSettings =
#   PatientLevelPrediction::createHyperparameterSettings(
#     search = "random", sampleSize = 50, randomSeed = 42
#   ))
```
