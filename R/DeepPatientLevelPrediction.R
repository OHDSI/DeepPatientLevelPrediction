# @file DeepPatientLevelPrediction.R
#
# Copyright 2022 Observational Health Data Sciences and Informatics
#
# This file is part of DeepPatientLevelPrediction
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#' @keywords internal
#' @importFrom dplyr %>%
#' @importFrom reticulate r_to_py py_to_r
#' @importFrom rlang .data
"_PACKAGE"

# package level global state
.globals <- new.env(parent = emptyenv())

#' PyTorch Module
#'
#' The `torch` module object is the equivalent of
#' `reticulate::import("torch")` and is provided mainly as a convenience.
#' Accessing the module initializes Python and requires the Python dependencies
#' listed in `SystemRequirements` in the package `DESCRIPTION` file.
#'
#' @returns The `torch` Python module (`python.builtin.module`).
#' @export
#' @usage NULL
#' @format An object of class `python.builtin.module`
#' @examplesIf reticulate::py_available(initialize = FALSE) && reticulate::py_module_available("torch")
#' # Requires the Python dependencies described in vignette("Installing").
#' torch$randn(10L)
torch <- NULL

.pythonRequirements <- c(
  "polars>=1.31.0",
  "pyarrow",
  "duckdb",
  "numpy",
  "torch>=2.7,<3",
  "tqdm"
)

.deepBindMessage <- paste0(
  "torch was imported before DeepPatientLevelPrediction was loaded, so a ",
  "workaround for a crash with the system OpenBLAS could not be applied. ",
  "If torch crashes in batched matrix multiplication, restart R and load ",
  "DeepPatientLevelPrediction first. See ",
  "https://github.com/OHDSI/DeepPatientLevelPrediction/issues/191"
)

.pythonImportError <- function(error) {
  stop(
    paste(
      "DeepPatientLevelPrediction could not initialize its Python environment.",
      "Install Python 3.11 or newer and the package requirements described in",
      "vignette('Installing', package = 'DeepPatientLevelPrediction').",
      "Original error:",
      conditionMessage(error)
    ),
    call. = FALSE
  )
}

# Temporary workaround for #191. cblas_sgemm_batch crashes on small matrices in
# DYNAMIC_ARCH builds of OpenBLAS without the fix from OpenBLAS PR #5980, such
# as 0.3.32 in Ubuntu 26.04. torch also exports this symbol, but R has already
# loaded OpenBLAS, so torch calls that copy unless imported with RTLD_DEEPBIND.
# Remove this once supported distributions ship the fix. Import failures are
# ignored here so that they are reported by the delayed torch import instead.
.importTorchWithDeepBind <- function(quiet = FALSE) {
  result <- reticulate::py_run_string(
    "
import os, sys
imported_without_deepbind = False
if hasattr(os, 'RTLD_DEEPBIND'):
    if 'torch' in sys.modules:
        imported_without_deepbind = not hasattr(sys.modules['torch'], '_dplp_deepbind')
    else:
        flags = sys.getdlopenflags()
        sys.setdlopenflags(flags | os.RTLD_DEEPBIND)
        try:
            import torch
            torch._dplp_deepbind = True
        except Exception:
            pass
        finally:
            sys.setdlopenflags(flags)
",
    local = TRUE,
    convert = FALSE
  )
  withoutDeepBind <- isTRUE(reticulate::py_to_r(result["imported_without_deepbind"]))
  if (withoutDeepBind && !isTRUE(quiet)) {
    message(.deepBindMessage)
  }
  invisible(withoutDeepBind)
}

# Called by reticulate's delay_load before importing torch; ignore Python
# initialization errors here so reticulate's on_error handler reports them.
.beforeTorchLoad <- function() {
  tryCatch(
    {
      warned <- .importTorchWithDeepBind(quiet = isTRUE(.globals$deepBindWarned))
      if (isTRUE(warned)) {
        .globals$deepBindWarned <- TRUE
      }
    },
    error = function(e) invisible(FALSE)
  )
}

.importPythonModule <- function(module, convert = TRUE) {
  path <- system.file("python", package = "DeepPatientLevelPrediction")
  warned <- .importTorchWithDeepBind(quiet = isTRUE(.globals$deepBindWarned))
  if (isTRUE(warned)) {
    .globals$deepBindWarned <- TRUE
  }
  reticulate::import_from_path(module, path = path, convert = convert)
}

.initializePythonBindings <- function(
    pyRequire = reticulate::py_require,
    pyImport = reticulate::import,
    pyAvailable = reticulate::py_available,
    pyModuleAvailable = reticulate::py_module_available,
    importDeepBind = .importTorchWithDeepBind) {
  pyRequire(
    .pythonRequirements,
    python_version = ">=3.11"
  )
  if (isTRUE(pyAvailable(initialize = FALSE))) {
    # Python is already initialized, so reticulate::import() ignores delay_load.
    # Apply RTLD_DEEPBIND before importing torch, and avoid failing package load
    # when the pre-initialized Python environment does not have torch installed.
    .globals$torchWithoutDeepBind <- isTRUE(importDeepBind(quiet = TRUE))
    if (!isTRUE(pyModuleAvailable("torch"))) {
      return(NULL)
    }
    return(pyImport(
      "torch",
      delay_load = list(on_error = .pythonImportError)
    ))
  }
  pyImport(
    "torch",
    delay_load = list(
      before_load = .beforeTorchLoad,
      on_error = .pythonImportError
    )
  )
}

# Package hooks run before covr can instrument the namespace. # nocov start
.onLoad <- function(libname, pkgname) {
  .globals$torchWithoutDeepBind <- FALSE
  .globals$deepBindWarned <- FALSE
  torch <<- .initializePythonBindings()
}

.onAttach <- function(libname, pkgname) {
  if (isTRUE(.globals$torchWithoutDeepBind) && !isTRUE(.globals$deepBindWarned)) {
    .globals$deepBindWarned <- TRUE
    packageStartupMessage(.deepBindMessage)
  }
}
# nocov end
