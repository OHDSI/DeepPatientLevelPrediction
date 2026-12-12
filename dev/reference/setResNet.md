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
    "cpu", batchSize = 1024, epochs = 50, seed = NULL)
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

## Value

A `modelSettings` S3 list for use with `PatientLevelPrediction`,
containing `param` (the hyperparameter grid) and `settings` (the model
class, estimator settings, and `PatientLevelPrediction` interface
hooks).

## Details

The defaults define one model, selected for patient-level prediction
tasks. To search hyperparameters, give several values;
`PatientLevelPrediction` searches them according to its
`hyperparameterSettings`.

## References

Gorishniy Y, Rubachev I, Khrulkov V, Babenko A (2021). Revisiting Deep
Learning Models for Tabular Data.
[doi:10.48550/arXiv.2106.11959](https://doi.org/10.48550/arXiv.2106.11959)
.

## Examples

``` r
# one model, with the default hyperparameters
resnetSettings <- setResNet()

# a hyperparameter search space (use random search in runPlp() for larger grids)
resnetSearch <- setResNet(
  numLayers = c(2, 4, 6),
  sizeHidden = c(128, 256, 512),
  hiddenFactor = c(1, 2),
  residualDropout = c(0.1, 0.2),
  hiddenDropout = c(0.2, 0.4),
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
