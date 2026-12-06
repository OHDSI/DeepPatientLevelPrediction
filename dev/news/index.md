# Changelog

## DeepPatientLevelPrediction 2.4.0.9999

New features - Fit the models through `PatientLevelPrediction`‘s model
interface, which needs `PatientLevelPrediction` 6.7.0. The model
settings are in its layout: `param` holds the values of each
hyperparameter and `settings` the model’s settings and the hooks
[`prepareDeepData()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/prepareDeepData.md),
[`trainDeepEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/trainDeepEstimator.md),
[`predictDeepEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/predictDeepEstimator.md)
and
[`saveLoadDeepEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/saveLoadDeepEstimator.md).
`PatientLevelPrediction` runs the hyperparameter search, the
cross-validation and the final fit, so: - The search is set with the
`hyperparameterSettings` of `runPlp()`: a grid search by default, or
`createHyperparameterSettings(search = "random", sampleSize = )`.
Settings that define more than 1,000 combinations give a warning. - Each
candidate is scored by the mean of its folds’ metric instead of by
pooling the folds’ predictions. -
`createHyperparameterSettings(validation = "trainValidation")` scores
each candidate on one validation fold, which `trainValidationSplit` did
before. - A candidate that runs out of memory is skipped with
`stopCandidate()`, and the search goes on. - An interrupted search
resumes where it stopped when it is run again with the same data and
settings, and the same `analysisPath`. The models’
[`fingerprintDeepData()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/fingerprintDeepData.md)
hook tells `PatientLevelPrediction` what counts as the same: the
processed data, the settings without the device or a generated seed, and
the contents of embedding and fine-tuning files.
`options(plp.resumeSearch = FALSE)` turns this off. - The results
database stores the model type as `"binary"` and the model, such as
`"ResNet"`, as the model name. - Choose the best epoch and stop early on
rows that each fit holds out, 10% of its training data stratified by
outcome by default (`holdoutFraction` in
[`setEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setEstimator.md)).
The epoch was chosen on the fold that also scored the candidate, and the
final model then replayed that fold’s epochs and learning rates on all
the training data. The final model is now fitted like the candidates, so
its predictions change. - Models saved by earlier versions still load
and predict the same. - Save models in a versioned plain-data format
(`model/metadata.json` + `model/weights.pt`, loaded with
`weights_only = TRUE`) and predict through a lightweight prediction-only
loader without constructing training objects (optimizer, criterion,
scheduler, or init strategy)
([\#200](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/200)).
Saved custom-embedding and fine-tuned models are now self-contained and
no longer require the original embeddings file or source model directory
at prediction time; temporal preprocessing settings are stored in
`metadata.json` and inherited when fine-tuning; and models saved on a
GPU fall back to CPU with a warning when loaded on a machine without
that GPU. - Add a `min_epochs` parameter to early stopping, so that
training runs for at least that many epochs before it can stop early
([\#36](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/36)). -
Start the bias of the output layer at the log-odds of the outcome rate
in the training data, controlled by `initOutputBias` in
[`setEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setEstimator.md)
and on by default. Models with rare outcomes no longer spend their first
epochs lowering all predictions to the outcome rate, which with few
batches per epoch let early stopping end training before the model
ranked patients. This removes most of the instability in ResNet learning
curves. It applies to models with a single-logit linear `head`, and not
to the learning rate search. - Add `gradClipNorm` and `deterministic` to
[`setEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setEstimator.md).
`gradClipNorm` limits the norm of the gradients at each optimizer step,
and several values are tuned as hyperparameters. `deterministic` makes
PyTorch use only deterministic algorithms, so that training on a GPU
with the same seed and data gives the same model. Both could only be set
by editing the estimator settings by hand, and deterministic training
then stayed on for later fits in the same session. -
[`setRealMLP()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setRealMLP.md)
takes `estimatorSettings` like the other model settings, so RealMLP’s
learning rate, batch size, epochs, seed, early stopping, `gradClipNorm`
and `deterministic` can be set and tuned. The default keeps the paper’s
training settings. A `scheduler` is ignored with a warning, because
RealMLP follows its own learning rate schedule. `learningRate = "auto"`
works too. -
[`setResNet()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setResNet.md)
and
[`setMultiLayerPerceptron()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setMultiLayerPerceptron.md)
default to one model, as
[`setTransformer()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setTransformer.md)
and
[`setRealMLP()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setRealMLP.md)
do. They defaulted to random searches of 100 of 154,880 and of 1,792
combinations; their help pages show those search spaces.
[`setResNet()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setResNet.md)
defaults to the model of
[`setDefaultResNet()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setDefaultResNet.md),
and
[`setTransformer()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setTransformer.md)
to the estimator settings of
[`setDefaultTransformer()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setDefaultTransformer.md):
weight decay 1e-4 and batches of 512, instead of 1e-6 and 1024. - A
`randomSample` larger than the number of combinations uses each
combination once, instead of being an error. -
[`setCustomEmbeddingModel()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setCustomEmbeddingModel.md)
and
[`setFinetuner()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setFinetuner.md)
store their init strategy as plain data, and
[`setCustomEmbeddingModel()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setCustomEmbeddingModel.md)
no longer starts Python. The model design now keeps the init strategy.
Models saved with the strategy object still load, predict and
fine-tune. -
[`setFinetuner()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setFinetuner.md)
tunes estimator settings with several values, like the other model
settings. - Add a `curvature` argument to
[`setCustomEmbeddingModel()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setCustomEmbeddingModel.md)
for Poincare embeddings trained in a ball whose curvature is not -1.
HypLL, which OHDSI/context uses, applies softplus to its curvature
parameter, so its default of 1, when not trained, is a curvature of
about -1.313.

Bug fixes - Avoid a segfault in batched matrix multiplication on Ubuntu
26.04. On Linux, torch is now imported with `RTLD_DEEPBIND` so that it
does not call the system OpenBLAS, which has a crash in
`cblas_sgemm_batch`. This is a temporary workaround until distributions
ship the OpenBLAS fix. A startup message explains the risk if torch was
already imported before the package loaded
([\#191](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/191)). -
Normalize custom embedding concept IDs for Polars 2
([\#189](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/189)). -
Restore the weights of the best epoch after training. Checkpoints shared
storage with the live model, so cross-validation predictions came from
the last epoch. - Select the automatic learning rate within each fold on
training data only, so that held-out outcomes no longer influence it. -
Give tied positive and negative predictions half credit in the AUC used
for early stopping and epoch selection. - Clear gradients between
learning rate finder trials. - Handle a loss minimum within the first
few learning rate finder steps. It failed with an `argmin` error, or
picked a rate from beyond the minimum. - Train the final model when the
data is smaller than one batch, instead of silently returning an
untrained model. - Score validation data whose last batch holds a single
patient, which failed with a zero-dimensional tensor error. - Report
training and validation loss per observation when the last batch is
incomplete. - Keep patients without any retained covariates when
training and predicting, and raise an error if predictions do not match
the cohort. - Pass the `beta2` setting of RealMLP to the optimizer.
AdamW used its default of 0.999 instead of RealMLP’s 0.95, so RealMLP
results change. - Assign custom embeddings to the right covariates.
Vectors were shifted to the preceding column, and depended on the order
of the embeddings file. A concept with more than one vector in the file
is now an error. - Make predictions independent of the padded sequence
width for custom embedding models, RealMLP with mean aggregation and
convolutional positional encodings. - Compute time token gaps in days
from the time reference: its `timePart` and `timeInterval` for temporal
sequence covariates, or the start day of each time window for covariates
with explicit windows. Raise an error if neither is available. - Leave
frozen RealMLP layers unchanged during data-dependent initialization. -
Use the requested `sigma` in `TemporalPE` when it is not learnable. It
was applied as exp(sigma), so the default of 1 acted as 2.72. - Add the
trainable offsets of `PoincareEmbeddings` in the tangent space at the
origin. For the Transformer and RealMLP they were combined with the
mapped vectors by Mobius addition, which is defined for points inside
the ball, not for tangent vectors. - Check that Poincare embeddings are
finite and inside the ball. Vectors outside it passed through without
being mapped, and vectors on its boundary became infinite. Compute the
log map accurately near the boundary and for small curvatures, and
reject trainable ball coordinates, which a Euclidean optimizer can move
outside the ball. - Apply the projection of custom embeddings, used when
the embeddings file has another dimension than the model, to custom
features only. Its bias was added once per patient for ResNet and MLP,
and to every padding and regular feature for the Transformer and
RealMLP. - Leave the batch given to custom embeddings unchanged. Its
custom features were set to zero, so RealMLP lost them in data-dependent
initialization. - Load custom embedding files saved from GPU tensors,
and reject Poincare embeddings too close to the boundary of the ball to
be mapped in their precision. - Give custom embedding vectors to binary
covariates only. A numeric covariate whose concept was in the embeddings
file, such as a measurement value, got the concept’s vector and lost its
value. - Name the combinations of `dimToken` and `numHeads` that are not
divisible in the error of
[`setTransformer()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setTransformer.md).
It pasted the two vectors element by element, so it could name a
combination that is divisible. - Stop with a clear error when
[`fitEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/fitEstimator.md)
gets training data without a `CovariateData` object, instead of an error
from deep inside the data mapping. - Predict with models loaded by
`loadPlpModel()` when the data store `analysisId` as doubles. The saved
covariate reference comes back from CSV with integer IDs, and joining it
to the data’s analysis reference failed with a polars `SchemaError`. -
Continue the hyperparameter search after a combination runs out of GPU
memory, and free that combination’s memory first. Since torch 2.5 the
error was not recognized, so the search stopped. The cleanup could not
free memory that the error’s traceback still referred to, and instead,
when more than 3 GB stayed allocated, emptied the storage of every CUDA
tensor, including those still in use. - Switch early stopping off when
`earlyStopping` has `useEarlyStopping = FALSE`. The setting was never
read, so training still stopped early. - Reject model settings in which
any value is out of range. The checks only failed when every value was,
so `dropout = c(-1, 0.5)` passed. Dropout must now also be below 1. -
Reject an unknown `hyperParamSearch`. Any value other than `"random"`,
such as a misspelling, ran the full grid. - Fine-tune models trained
with custom embeddings, and RealMLP models
([\#198](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/198)).
The fine-tuner rebuilt the network without its custom embeddings, so the
saved weights did not fit, and RealMLP had no `reset_head()`. - Keep the
defaults of the temporal settings that a partial `temporalSettings` list
leaves out. A partial list had `timeTokens = FALSE`, while the
argument’s default has `TRUE`. Unknown names, such as `time_tokens`, are
now an error; they were passed on next to the default. - Pass positional
encoding options written in camelCase, such as `kernelSize`, to the
encoding. Options an encoding does not take were dropped without a
message, and now give a warning. - Reject `tokenAggregation = "mean"`
with `paperMode = TRUE` in
[`setRealMLP()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setRealMLP.md).
RealMLP sums the tokens in paper mode, so it silently replaced the
setting. - Use the slopes of the ALiBi paper in `ALiBiPE`. A wrong
formula gave other slopes for every number of heads but 4, for example
2^-3 to 2^-24 instead of 2^-1 to 2^-8 for 8 heads, and numbers of heads
that are not a power of two failed. Saved models keep the slopes they
were trained with. - Build `ResLayer` without dropout, which failed in
`forward`. - Let the learning rate finder use the model’s own loss and
label smoothing, as training does. It failed for RealMLP in paper mode,
which has two outputs.

Removed - Remove the package’s own hyperparameter search,
cross-validation and final fit: `gridCvDeep()`, the replay of the
learning rate schedule in the final fit, and the training cache.
`PatientLevelPrediction` resumes an interrupted search instead. - Remove
settings that no function of the package sets, and that could only be
reached by editing the model or estimator settings by hand. Models
fitted with the package’s own settings train and predict exactly as
before. - Remove RealMLP’s wide branch: a linear model added to the
network’s logit, with coefficient files to start it from, freezing of
either part, an L1 penalty, weighting by the linear model’s uncertainty,
and starting the whole model from a file. It is kept on the branch
`archive/realmlp-wide-branch`. - Remove the `concat_num`,
`token_aggregation` and numerical bias options of ResNet and the MLP,
and the `concatenate` numeric embedding mode, which only `concat_num`
used. - Remove the optimizer parameter groups of ResNet and the MLP.
With their default factors they trained exactly like a single group. -
Remove parallel data loading workers, input fingerprints, batch
diagnostics, the `previous_epochs` epoch offset and an unused `prefix`
setting. - Remove code that could not work: the `plpData` branch of
[`predictDeepEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/predictDeepEstimator.md),
the `numericalIndex` branch of the dataset creation,
`convert_to_long()`, and `extras/example_plp5.R`, which called functions
that do not exist. Also remove the placeholder scheduler of
[`setRealMLP()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setRealMLP.md),
which RealMLP’s learning rate schedule bypassed. - Move RealMLP’s own
training settings out of the estimator settings: label smoothing, the
learning rate multipliers and the data-dependent initialization settings
are model parameters, and the schedules, AdamW’s `betas` and `eps` and
the weight decay of biases belong to the RealMLP model. RealMLP trains
as before. Estimator settings edited by hand to change them no longer
have an effect. - Remove the retry of the optimizer without `betas` and
`eps` when it failed. Options that a model gives the optimizer, such as
RealMLP’s `betas`, are now passed only to optimizers that take them, and
the others give a warning. - Remove the second way that ResNet and the
MLP pooled custom embeddings, which summed the tokens and divided by
their number. They now take the mean of the tokens like the other
models, so predictions of saved custom embedding models change only by
rounding.

Deprecated - The `device` argument of
[`setRealMLP()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setRealMLP.md).
Use `estimatorSettings = setEstimator(device = )`. -
[`setDefaultResNet()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setDefaultResNet.md)
and
[`setDefaultTransformer()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setDefaultTransformer.md).
[`setResNet()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setResNet.md)
and
[`setTransformer()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setTransformer.md)
now default to the same models. -
[`fitEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/fitEstimator.md).
Use
[`PatientLevelPrediction::fitPlp()`](https://ohdsi.github.io/PatientLevelPrediction/reference/fitPlp.html)
or `runPlp()`, which fit the package’s models through their hooks. - The
`hyperParamSearch`, `randomSample` and `randomSampleSeed` arguments of
the model settings. Set the search with `hyperparameterSettings` in
`runPlp()`. A random search given with them is still drawn when the
settings are created. - The `trainValidationSplit` argument of
[`setEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setEstimator.md),
which is ignored. Use
`createHyperparameterSettings(validation = "trainValidation")`.

Runtime and compatibility - Require Python 3.11 or newer. Python 3.10
reached end-of-life in October 2026, and duckdb 2.0.0 requires Python
3.11. - Require PatientLevelPrediction 6.6.0 or newer, which added
tuning metrics. - Models trained with custom embeddings, RealMLP mean
aggregation, time tokens, convolutional positional encodings or a fixed
`TemporalPE` sigma compute their inputs differently now. Predictions
from such saved models change, so retrain them. - Poincare embeddings
with vectors outside the ball are now an error, also when predicting
with a model saved by an earlier version. - Drop the `nvidia-ml-py`
Python dependency. - Stop registering `r_to_py()` and `py_to_r()`
methods for data frames for the whole R session. Once the package was
loaded, every data frame that reticulate converted became a polars
DataFrame instead of a pandas one, also in other packages and in users’
own code. The package now converts its own data frames.

Documentation and CI - Add an Ubuntu 26.04 CI job and a regression test
for batched matrix multiplication. - Stop pinning Python duckdb on macOS
CI, because version 1.5.2 cannot read files written by R duckdb 2.0.0. -
Update `tlmgr` before installing LaTeX packages in the R-devel CI job. -
Opt into the Eunomia integration tests with
`DPLP_RUN_INTEGRATION_TESTS=true`, separately from the Python tests
(`DPLP_RUN_PYTHON_TESTS=true`). Running Python tests no longer downloads
Eunomia and fits a model before the first test. Most tests now use
PatientLevelPrediction’s simulated data; only the runPlp() checks on
real data, the result uploads and the temporal Transformer test need
Eunomia. - Check the Python backend with ruff in CI. - Measure test
coverage on one CI job instead of all three Linux jobs, and add coverage
of the Python backend, which covr cannot see. - Document the 12
positional encodings and their options in the temporal transformer
vignette.

## DeepPatientLevelPrediction 2.4.0

New features - Add hyperparameter tuning support for RealMLP.

Bug fixes - Keep temporal dataset `feature_ids`, `feature_values`, and
`time_ids` aligned when multiple features share the same time ID.

Documentation and CI - Refresh RealMLP examples for current grid/random
tuning behavior. - Add a dedicated temporal transformer vignette. -
Update CI and installation guidance to validate the recommended Python
environment with Python 3.14 and torch 2.12.1. - Pin Python duckdb to
1.5.2 on macOS CI to avoid intermittent shutdown segfaults. - Limit
push-triggered R CMD checks to `develop` and `main` while keeping pull
request checks enabled for all branches. - Refresh vignette wording and
examples for current runtime guidance.

## DeepPatientLevelPrediction 2.3.0

New features - Add core `RealMLP` support for tabular deep learning,
including paper-style numeric embeddings, schedules, and data-dependent
initialization (PR
[\#171](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/171)) -
Add dropout support to `TemporalPE` and test coverage for
positional-encoding dropout behavior (PR
[\#165](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/165))

Bug fixes - Replace deprecated `pynvml` with `nvidia-ml-py` (PR
[\#167](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/167),
closes
[\#166](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/166)) -
Improve expand-component handling and add regression tests (PR
[\#164](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/164)) -
Fix estimator seed casting, prediction shaping, and custom-embedding /
Poincare model paths for current torch and reticulate behavior (PR
[\#171](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/171))

Runtime and compatibility - Relax the torch requirement to
`torch>=2.7,<3` and validate against `torch==2.10.0` in stable CI lanes
(PR
[\#171](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/171)) -
Add a Python 3.10 compatibility lane using the latest available torch
(PR
[\#171](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/171)) -
Clean `torchinductor_runner` artifacts during `R CMD check` (PR
[\#171](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/171))

Documentation and CI - Update installation guidance to recommend `uv`
and Python 3.12 (PR
[\#171](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/171)) -
Update GitHub Actions checks to use Python 3.12 by default and fix
Windows torch installation handling (PR
[\#171](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/171)) -
Update pkgdown link checking for current `lychee` CLI behavior (PR
[\#171](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/171))

## DeepPatientLevelPrediction 2.2.0

- \[Feature\] Add positional encodings that use `timeId` (PR
  [\#154](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/154)):
  - `SinusoidalPE`: Absolute sinusoidal positional embeddings using
  - `LearnablePE`: Learnable absolute positional embeddings
  - `TapePE`: Time-absolute Positional Encodings (`tAPE`)
  - `RotaryPE`: Rotary position embeddings (`RoPE`)
  - `RelativePE`: Relative positional embeddings (`RPE`)
  - `EfficientRPE`: Efficient relative positional embeddings (`eRPE`)
  - `TemporalPE`: Combines an absolute temporal embedding and a semantic
    one
  - `StochasticConvPE`: Relative learnable positional embedding
    (`convSPE`)
  - `HybridRoPEconvPE`: Combines `RoPE` and `convSPE`
  - `TUPE`: Transformer with learnable positional encoding (`TUPE`)
  - `ALiBiPE`: Attention with linear biases (`ALiBi`)
- \[Feature\] Use `py_require` from reticulate to manage python
  dependencies and update min requirements (PR
  [\#150](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/150))
- \[Internal\] Refactor transformer/dataset/embedding classes to use the
  same code whether temporal or not (PR
  [\#147](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/147))
- \[Feature\] Use train/validation split for model selection instead of
  cross validation (PR
  [\#145](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/145))
- \[Feature\] Temporal transformer added which supports RoPE and time
  tokens (PR
  [\#147](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/147))
- \[Feature\] Temporal data processing added (PR
  [\#147](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/147))
- \[CI\] Use uv for python in github actions (PR
  [\#136](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/136))
- \[Feature\] Add an option to use torch compile (PR
  [\#133](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/133))
- \[Feature\] More efficient conversions from polars to torch in dataset
  processing (PR
  [\#133](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/133))
- \[CI\] Automatically detect broken links in docs using github actions
- \[Feature\] Initialize models with embeddings, including Poincare (PR
  [\#125](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/125)
  and PR
  [\#130](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/130))
- \[Feature\] Model initialization made more flexible with classes (PR
  [\#124](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/124))

## DeepPatientLevelPrediction 2.1.0

- Added basic transfer learning functionality. See
  vignette(“TransferLearning”)
- Add a gpu memory cleaner to clean cached memory after out of memory
  error
- The python module torch is now accessed through an exported function
  instead of loading the module at package load
- Added gradient accumulation. Studies running at different sites using
  different hardware can now use same effective batch size by
  accumulating gradients.
- Refactored out the cross validation from the hyperparameter tuning
- Remove predictions from non-optimal hyperparameter combinations to
  save space
- Only use html vignettes
- Rename MLP to MultiLayerPerceptron

## DeepPatientLevelPrediction 2.0.3

- Hotfix: Fix count for polars v0.20.x

## DeepPatientLevelPrediction 2.0.2

- Ensure output from predict_proba is numeric instead of 1d array
- Refactoring: Move cross-validation to a separate function
- Refactoring: Move paramsToTune to a separate function
- linting: Enforcing HADES style
- Calculate AUC ourselves with torch, get rid of scikit-learn dependency
- added Andromeda to dev dependencies

## DeepPatientLevelPrediction 2.0.1

- Connection parameter fixed to be in line with newest polars
- Fixed a bug where LRFinder used a hardcoded batch size
- Seed is now used in LRFinder so it’s reproducible
- Fixed a bug in NumericalEmbedding
- Fixed a bug for Transformer and numerical features
- Fixed a bug when resuming from a full TrainingCache (thanks Zoey Jiang
  and Linying Zhang )
- Updated installation documentation after feedback from HADES hackathon
- Fixed a bug where order of numeric features wasn’t conserved between
  training and test set
- TrainingCache now only saves prediction dataframe for the best
  performing model

## DeepPatientLevelPrediction 2.0.0

- New backend which uses PyTorch through reticulate instead of torch in
  R
- All models ported over to python
- Dataset class now in python
- Estimator class in python
- Learning rate finder in python
- Added input checks and tests for wrong inputs
- Training-cache for single hyperparameter combination added
- Fixed empty test for training-cache

## DeepPatientLevelPrediction 1.1.6

- Caching and resuming of hyperparameter iterations

## DeepPatientLevelPrediction 1.1.5

- Fix bug where device function was not working for LRFinder

## DeepPatientLevelPrediction 1.1.4

- Remove torchopt dependency since AdamW is now in torch
- Update torch dependency to \>=0.10.0
- Allow device to be a function that resolves during Estimator
  initialization

## DeepPatientLevelPrediction 1.1.3

- Fix actions after torch updated to v0.10
  ([\#65](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/65))

## DeepPatientLevelPrediction 1.1.2

- Fix bug introduced by removing modelType from attributes
  ([\#59](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/59))

## DeepPatientLevelPrediction 1.1

- Check for if number of heads is compatible with embedding dimension
  fixed
  ([\#55](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/55))
- Now transformer width can be specified as a ratio of the embedding
  dimensions (dimToken),
  ([\#53](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/53))
- A custom metric can now be defined for earlyStopping and learning rate
  schedule
  ([\#51](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/51))
- Added a setEstimator function to configure the estimator
  ([\#51](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/51))
- Seed added for model weight initialization to improve reproducibility
  ([\#51](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/51))
- Added a learning rate finder for automatic calculation of learning
  rate
  ([\#51](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/51))
- Add seed for sampling hyperparameters
  ([\#50](https://github.com/OHDSI/DeepPatientLevelPrediction/issues/50))
- used vectorised torch operations to speed up data conversion in torch
  dataset

## DeepPatientLevelPrediction 1.0.2

- Fix torch binaries issue when running tests from other github actions
- Fix link on website
- Fix tidyselect to silence warnings.

## DeepPatientLevelPrediction 1.0.1

- Added changelog to website
- Added a first model tutorial
- Fixed small bug in default ResNet and Transformer

## DeepPatientLevelPrediction 1.0.0

- created an Estimator R6 class to handle the model fitting
- Added three non-temporal models. An MLP, a ResNet and a Transformer
- ResNet and Transformer have default versions of hyperparameters
- Created tests and documentation for the package
