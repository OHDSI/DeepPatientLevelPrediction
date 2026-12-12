# Create Transformer Settings

Creates model and hyperparameter-search settings for either a
non-temporal or temporal transformer.

## Usage

``` r
setTransformer(
  numBlocks = 3,
  dimToken = 192,
  dimOut = 1,
  numHeads = 8,
  attDropout = 0.2,
  ffnDropout = 0.1,
  dimHidden = 256,
  dimHiddenRatio = NULL,
  temporal = FALSE,
  temporalSettings = list(positionalEncoding = list(name = "SinusoidalPE", dropout =
    0.1), maxSequenceLength = 256, truncation = "tail", timeTokens = TRUE),
  estimatorSettings = setEstimator(learningRate = "auto", weightDecay = 1e-04, batchSize
    = 512, epochs = 10, seed = NULL, device = "cpu")
)
```

## Arguments

- numBlocks:

  Number of transformer blocks.

- dimToken:

  Token dimension, which is also the embedding dimension.

- dimOut:

  Output dimension, usually one for binary prediction.

- numHeads:

  Number of attention heads.

- attDropout:

  Attention-dropout probability.

- ffnDropout:

  Feed-forward-network dropout probability.

- dimHidden:

  Hidden dimension of the feed-forward network.

- dimHiddenRatio:

  Feed-forward hidden dimension as a ratio of `dimToken`. Exactly one of
  `dimHidden` and `dimHiddenRatio` must be `NULL`.

- temporal:

  Whether to configure a transformer for temporal covariates.

- temporalSettings:

  A list with `positionalEncoding`, `maxSequenceLength`, `truncation`,
  and `timeTokens`. Settings left out keep their defaults, and other
  names are an error. The only supported truncation strategy is
  `"tail"`. The options in `positionalEncoding`, other than its `name`,
  are passed to the encoding and may be written in camelCase; options
  the encoding does not take give a warning.

- estimatorSettings:

  Estimator settings created by
  [`setEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setEstimator.md).

## Value

A `modelSettings` S3 list for use with `PatientLevelPrediction`,
containing `param` (the hyperparameter grid) and `settings` (the model
class, estimator settings, optional `temporalSettings`, and
`PatientLevelPrediction` interface hooks).

## Details

For temporal data, positional encoding can be configured through
`temporalSettings`.

## References

Gorishniy Y, Rubachev I, Khrulkov V, Babenko A (2021). Revisiting Deep
Learning Models for Tabular Data.
[doi:10.48550/arXiv.2106.11959](https://doi.org/10.48550/arXiv.2106.11959)
.

## Examples

``` r
transformerSettings <- setTransformer(
  numBlocks = 2,
  dimToken = 64,
  numHeads = 4,
  dimHidden = 128
)

temporalSettings <- setTransformer(
  numBlocks = 1,
  dimToken = 32,
  numHeads = 4,
  dimHidden = 64,
  temporal = TRUE,
  temporalSettings = list(
    positionalEncoding = "SinusoidalPE",
    maxSequenceLength = 128,
    truncation = "tail",
    timeTokens = TRUE
  )
)
```
