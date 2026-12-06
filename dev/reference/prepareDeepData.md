# Prepare Training Data for a Deep Learning Model

The `prepareData` hook of the package's models for
`PatientLevelPrediction`: it maps the covariates to columns and builds
the PyTorch dataset that
[`trainDeepEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/trainDeepEstimator.md)
and
[`predictDeepEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/predictDeepEstimator.md)
use.

## Usage

``` r
prepareDeepData(trainData, map = NULL, settings)
```

## Arguments

- trainData:

  A training-data object from `PatientLevelPrediction`.

- map:

  Unused; the mapping of a fine-tuned model comes from `settings`.

- settings:

  The `settings` of the model settings.

## Value

A list with the dataset in `dataMatrix`, the `labels` and the covariate
reference in `covariateRef`.
