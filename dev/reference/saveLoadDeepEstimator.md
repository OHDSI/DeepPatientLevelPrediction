# Save and Load Deep Learning Models

The save handler of the package's models for `PatientLevelPrediction`.
`savePlpModel()` writes the fitted model to a folder `model` in the
model folder, and `loadPlpModel()` gives the path of that folder, which
[`predictDeepEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/predictDeepEstimator.md)
reads.

## Usage

``` r
saveLoadDeepEstimator()
```

## Value

A named list with `fileName` (`"model"`), `save` (function writing the
model artifacts to disk), and `load` (function returning the model
directory path).
