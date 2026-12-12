# Create Model Settings with Custom Embeddings

Configures a model to use supplied embeddings, such as Poincare
embeddings or embeddings from a foundation model.

## Usage

``` r
setCustomEmbeddingModel(
  embeddingFilePath,
  modelSettings = setTransformer(numBlocks = 3, dimToken = 16, dimOut = 1, numHeads = 4,
    attDropout = 0.2, ffnDropout = 0.1, dimHidden = 32, estimatorSettings =
    setEstimator(learningRate = "auto", weightDecay = 1e-04, batchSize = 256, epochs = 2,
    seed = NULL, device = "cpu")),
  embeddingsClass = "CustomEmbeddings",
  curvature = 1
)
```

## Arguments

- embeddingFilePath:

  Path to a PyTorch file containing a dictionary with `concept_ids`, a
  PyTorch long tensor, and `embeddings`, a PyTorch float tensor. Binary
  covariates whose concept ID is in the file get its vector. Numeric
  covariates, such as measurement values, keep their regular embedding,
  which is scaled by the value, because a concept vector does not carry
  a value.

- modelSettings:

  Settings for a model with an embedding layer named `embedding`. The
  supplied embeddings replace that layer.

- embeddingsClass:

  Embedding implementation, either `"CustomEmbeddings"` or
  `"PoincareEmbeddings"`.

- curvature:

  For `"PoincareEmbeddings"`, the magnitude `c` of the curvature `-c` of
  the Poincare ball that the embeddings were trained in. The norm of
  every embedding must be below `1 / sqrt(c)`. This is the curvature
  itself, not the parameter of a library that transforms it: HypLL, used
  by OHDSI/context, applies softplus, so an untrained curvature
  parameter of 1 there means `c = log(1 + exp(1))`, about 1.313. If the
  curvature was trained, use its final value after softplus.

## Value

A `modelSettings` S3 list (the input `modelSettings` with
`settings$estimatorSettings$initStrategy` set to the custom-embedding
configuration list).

## Examples

``` r
# setCustomEmbeddingModel() validates and records the embedding file path
# in plain R without starting Python. During actual training, the file must
# be a PyTorch file containing a dictionary with `concept_ids` and
# `embeddings` tensors.
embeddingFilePath <- tempfile(fileext = ".pt")
file.create(embeddingFilePath)
#> [1] TRUE

modelSettings <- setCustomEmbeddingModel(
  embeddingFilePath = embeddingFilePath,
  modelSettings = setTransformer()
)
modelSettings$settings$estimatorSettings$initStrategy$embeddingClass
#> [1] "CustomEmbeddings"

# Clean up this example's temporary file. In real use, keep it until
# training finishes; the saved model embeds the matched weights and needs
# no external file at prediction time.
unlink(embeddingFilePath)
```
