# Fit a Deep Learning Estimator

Deprecated: `PatientLevelPrediction` fits the package's models through
its model interface. Use
[`PatientLevelPrediction::fitPlp()`](https://ohdsi.github.io/PatientLevelPrediction/reference/fitPlp.html),
or `runPlp()`.

## Usage

``` r
fitEstimator(
  trainData,
  modelSettings,
  analysisId,
  analysisPath,
  hyperparameterSettings = NULL,
  ...
)
```

## Arguments

- trainData:

  A prepared training-data object produced by `PatientLevelPrediction`.

- modelSettings:

  A `modelSettings` object created by one of this package's
  model-setting functions.

- analysisId:

  Identifier for the analysis.

- analysisPath:

  Directory for the analysis.

- hyperparameterSettings:

  Hyperparameter settings from
  [`PatientLevelPrediction::createHyperparameterSettings()`](https://ohdsi.github.io/PatientLevelPrediction/reference/createHyperparameterSettings.html).

- ...:

  Unused.

## Value

A `plpModel` object.
