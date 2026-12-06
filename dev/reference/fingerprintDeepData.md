# Fingerprint the Data and Settings of a Hyperparameter Search

The `fingerprint` hook of the package's models for
`PatientLevelPrediction`, which resumes an interrupted hyperparameter
search only when the data and the settings are the same.
`PatientLevelPrediction` can't fingerprint the PyTorch dataset or the
settings' Python objects and delayed settings itself, so this describes
them as plain data.

## Usage

``` r
fingerprintDeepData(dataMatrix, labels, settings)
```

## Arguments

- dataMatrix:

  The data that
  [`prepareDeepData()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/prepareDeepData.md)
  prepared.

- labels:

  The labels of the training data.

- settings:

  The `settings` of the model settings.

## Value

A list of plain data.

## Details

The device is left out, because it changes where a model is trained, not
what is trained, and so is a seed that was drawn because none was given.
Embedding and fine-tuning files are identified by their contents, since
a path can hold new weights or embeddings in a later run.
