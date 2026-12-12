# Fit a Deep Learning Model for One Set of Hyperparameters

The `train` hook of the package's models for `PatientLevelPrediction`.
It holds out part of the rows, stratified by outcome, to choose the best
epoch and to stop early, and fits on the rest.

## Usage

``` r
trainDeepEstimator(dataMatrix, labels, hyperParameters, settings)
```

## Arguments

- dataMatrix:

  The prepared data, or some of its rows.

- labels:

  The labels of those rows.

- hyperParameters:

  A named list with one value per hyperparameter.

- settings:

  The `settings` of the model settings.

## Value

The fitted Python `Estimator` object (`python.builtin.object`) for the
candidate hyperparameters.
