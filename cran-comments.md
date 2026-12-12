## Release summary

This is the first CRAN submission of DeepPatientLevelPrediction. The package
provides deep learning models for the PatientLevelPrediction framework using
PyTorch through reticulate.

## Test environments

* Local Ubuntu 24.04.4 LTS (R release)
* GitHub Actions: ubuntu-24.04 (R-release & R-devel without Python),
  ubuntu-26.04 (R-release), macOS-latest (R-release), windows-latest (R-release)
* TODO before CRAN upload: win-builder (R-devel and R-release) and mac-builder

## R CMD check results

0 errors | 0 warnings | 1 note

* This is a new submission.

Notes for reviewers:

* Python is an optional runtime requirement declared via `SystemRequirements`
  and `reticulate::py_require()`. Python is never initialized during package
  installation, loading, runnable examples, vignettes, or CRAN-safe tests.
  PyTorch-dependent examples are guarded with
  `reticulate::py_available(initialize = FALSE) && reticulate::py_module_available("torch")`
  so there are no `\dontrun{}` blocks and no Python initialization occurs on CRAN.
* The internal functions `prepareDeepData()`, `trainDeepEstimator()`,
  `saveLoadDeepEstimator()`, and `fingerprintDeepData()` are exported and
  marked `@keywords internal` because `PatientLevelPrediction` invokes them by
  `"pkg::fn"` name as model interface hooks. `predictDeepEstimator()` is
  documented publicly as a user-callable prediction entry point.
* The package also passes `R CMD check` with suggested packages unavailable
  (`_R_CHECK_DEPENDS_ONLY_=true`).
* Possible spellcheck false positives in `DESCRIPTION`: `et`, `al`,
  `Gorishniy`, `Holzmüller`, `multilayer`, `perceptrons`.

## Reverse dependencies

There are no reverse dependencies because this is a new submission.
