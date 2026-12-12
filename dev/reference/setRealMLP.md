# Create RealMLP Settings

Creates model and hyperparameter-search settings for RealMLP binary
classification.

## Usage

``` r
setRealMLP(
  numLayers = 3L,
  sizeHidden = 256L,
  dropout = 0.15,
  sizeEmbedding = 64L,
  labelSmoothing = 0,
  numericEmbeddingMode = "scale",
  numericNumFrequencies = 8L,
  numericPeriodicInitStd = 0.1,
  numericPbldHiddenDim = 16L,
  numericPbldEmbeddingDim = 4L,
  dataDependentInitMode = "paper_lsuv",
  dataDependentInitTargetVar = 1,
  dataDependentInitMaxRows = 65536L,
  dataDependentInitGainClip = 10,
  dataDependentInitBiasRefitSteps = 2L,
  scalingLrMult = 6,
  biasLrMult = 0.1,
  actLrMult = 0.1,
  embeddingLrMult = 0.1,
  paperMode = TRUE,
  tokenAggregation = "auto",
  featureScaleMode = "auto",
  estimatorSettings = setEstimator(learningRate = 0.002, weightDecay = 0.02, batchSize =
    256L, epochs = 256L, scheduler = NULL, earlyStopping = NULL, metric = "loss")
)
```

## Arguments

- numLayers:

  Number of hidden layers (default `3L`).

- sizeHidden:

  Width of each hidden layer (default `256L`).

- dropout:

  Base dropout probability (default `0.15`; scheduled with a flat-cosine
  schedule).

- sizeEmbedding:

  Embedding dimension for compatibility with the shared embedding layer
  (default `64L`).

- labelSmoothing:

  Label-smoothing epsilon (default `0.0`).

- numericEmbeddingMode:

  Numeric token embedding mode: `"scale"`, `"pl"` (periodic-linear), or
  `"pbld"` (periodic-linear-bias-dense).

- numericNumFrequencies:

  Number of periodic frequencies for `"pl"` and `"pbld"` numeric
  embeddings.

- numericPeriodicInitStd:

  Standard deviation used to initialize periodic frequencies.

- numericPbldHiddenDim:

  Hidden width for each per-feature `"pbld"` block.

- numericPbldEmbeddingDim:

  Low-dimensional `"pbld"` output width before projection.

- dataDependentInitMode:

  Data-dependent initialization mode: `"paper_lsuv"` (layer-sequential
  unit-variance) or `"current"`.

- dataDependentInitTargetVar:

  Target pre-activation variance per neuron.

- dataDependentInitMaxRows:

  Maximum sampled rows used for initialization statistics (`0` uses all
  sampled rows).

- dataDependentInitGainClip:

  Optional clip on layer-sequential unit-variance gain multipliers
  (values greater than `1` enable clipping).

- dataDependentInitBiasRefitSteps:

  Number of bias-recentering iterations during data-dependent
  initialization.

- scalingLrMult:

  Learning-rate multiplier for feature-scaling parameters (default
  `6.0`).

- biasLrMult:

  Learning-rate multiplier for bias parameters (default `0.1`).

- actLrMult:

  Learning-rate multiplier for parametric activation parameters (default
  `0.1`).

- embeddingLrMult:

  Learning-rate multiplier for embedding parameters (default `0.1`).

- paperMode:

  If `TRUE`, enforce paper-aligned defaults where possible.

- tokenAggregation:

  Token aggregation mode: `"auto"`, `"mean"`, `"sum"`, or
  `"sum_len_norm"`.

- featureScaleMode:

  Feature scale mode: `"auto"`, `"scalar"`, or `"vector"`.

- estimatorSettings:

  Estimator settings created by
  [`setEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setEstimator.md).
  The default trains as in the RealMLP paper: AdamW with learning rate
  2e-3 and weight decay 0.02, batches of 256 and 256 epochs, keeping the
  epoch with the lowest validation loss. RealMLP follows its own
  learning-rate schedule, so a `scheduler` is ignored with a warning,
  and its own loss, so `criterion` is not used. Early stopping is
  possible, but the paper trains for all epochs.

## Value

A `modelSettings` S3 list for use with `PatientLevelPrediction`,
containing `param` (the hyperparameter grid) and `settings` (the model
class, estimator settings, and `PatientLevelPrediction` interface
hooks).

## Details

Preprocessing, including robust scaling and clipping, is handled
upstream.

## References

Holzmüller D, Grinsztajn L, Steinwart I (2024). Better by Default:
Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data.
[doi:10.48550/arXiv.2407.04491](https://doi.org/10.48550/arXiv.2407.04491)
.

## Examples

``` r
realMlpSettings <- setRealMLP(
  sizeHidden = c(128, 256),
  dropout = c(0.1, 0.2)
)
realMlpSettings$param$sizeHidden
#> [1] 128 256
```
