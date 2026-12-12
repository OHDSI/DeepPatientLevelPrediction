test_that("package loading and settings do not initialize Python", {
  # other test files may have started Python already
  skip_if(.pythonRequested)

  expect_false(reticulate::py_available(initialize = FALSE))

  estimator <- setEstimator(seed = 1)
  expect_s3_class(estimator$optimizer, "delayed")
  expect_s3_class(estimator$scheduler, "delayed")
  expect_s3_class(estimator$criterion, "delayed")
  # checking the scheduler doesn't evaluate its torch expression
  expect_false(isDelayedNull(estimator$scheduler))
  expect_true(isDelayedNull(setEstimator(seed = 1, scheduler = NULL)$scheduler))
  expect_false(reticulate::py_available(initialize = FALSE))

  # the init strategy of custom embeddings is plain data, built in Python later
  embeddingFile <- withr::local_tempfile(fileext = ".pt", lines = "")
  customEmbeddingSettings <- setCustomEmbeddingModel(embeddingFile)
  expect_equal(
    customEmbeddingSettings$settings$estimatorSettings$initStrategy,
    list(
      name = "customEmbedding",
      embeddingClass = "CustomEmbeddings",
      embeddingFile = normalizePath(embeddingFile),
      curvature = 1
    )
  )
  expect_false(reticulate::py_available(initialize = FALSE))
})

test_that("isDelayedNull evaluates delayed settings created before delaySetting()", {
  # setEstimator() kept the quosure under the setting's own name
  oldDelayed <- function(value) {
    scheduler <- rlang::quo(value)
    structure(function() rlang::eval_tidy(scheduler), class = c("delayed", "function"))
  }
  expect_true(isDelayedNull(oldDelayed(NULL)))
  expect_false(isDelayedNull(oldDelayed(list(params = list(patience = 1)))))
  expect_true(isDelayedNull(delaySetting(rlang::quo(NULL))))
})

test_that("Python bindings declare requirements and delay the torch import", {
  calls <- new.env(parent = emptyenv())
  torchModule <- new.env(parent = emptyenv())
  initializePythonBindings <- getFromNamespace(
    ".initializePythonBindings",
    "DeepPatientLevelPrediction"
  )
  pythonImportError <- getFromNamespace(
    ".pythonImportError",
    "DeepPatientLevelPrediction"
  )

  result <- initializePythonBindings(
    pyRequire = function(packages, python_version) {
      calls$packages <- packages
      calls$pythonVersion <- python_version
    },
    pyImport = function(module, delay_load) {
      calls$module <- module
      calls$delayLoad <- delay_load
      torchModule
    },
    pyAvailable = function(initialize = FALSE) FALSE
  )

  expect_identical(result, torchModule)
  expect_setequal(
    calls$packages,
    c(
      "polars>=1.31.0",
      "pyarrow",
      "duckdb",
      "numpy",
      "torch>=2.7,<3",
      "tqdm"
    )
  )
  expect_identical(calls$pythonVersion, ">=3.11")
  expect_identical(calls$module, "torch")
  expect_identical(calls$delayLoad$on_error, pythonImportError)
  expect_identical(
    calls$delayLoad$before_load,
    getFromNamespace(".beforeTorchLoad", "DeepPatientLevelPrediction")
  )
})

test_that("pre-initialized Python applies RTLD_DEEPBIND first and handles missing torch", {
  initializePythonBindings <- getFromNamespace(
    ".initializePythonBindings",
    "DeepPatientLevelPrediction"
  )
  globals <- getFromNamespace(".globals", "DeepPatientLevelPrediction")
  prevFlag <- globals$torchWithoutDeepBind
  withr::defer(globals$torchWithoutDeepBind <- prevFlag)

  # When Python is initialized and torch is absent, loading does not fail
  importCalled <- FALSE
  resMissing <- initializePythonBindings(
    pyRequire = function(...) invisible(),
    pyImport = function(...) {
      importCalled <<- TRUE
      stop("should not import torch when unavailable")
    },
    pyAvailable = function(initialize = FALSE) TRUE,
    pyModuleAvailable = function(module) FALSE,
    importDeepBind = function(quiet = FALSE) FALSE
  )
  expect_null(resMissing)
  expect_false(importCalled)

  # When Python is initialized and torch is available, DeepBind runs before pyImport
  order <- character()
  sentinel <- new.env(parent = emptyenv())
  resPresent <- initializePythonBindings(
    pyRequire = function(...) order <<- c(order, "require"),
    pyImport = function(module, delay_load) {
      order <<- c(order, paste0("import:", module))
      sentinel
    },
    pyAvailable = function(initialize = FALSE) TRUE,
    pyModuleAvailable = function(module) TRUE,
    importDeepBind = function(quiet = FALSE) {
      expect_true(quiet)
      order <<- c(order, "deepbind")
      TRUE
    }
  )
  expect_identical(resPresent, sentinel)
  expect_equal(order, c("require", "deepbind", "import:torch"))
  expect_true(globals$torchWithoutDeepBind)
})

test_that("Python import failures include installation guidance", {
  pythonImportError <- getFromNamespace(
    ".pythonImportError",
    "DeepPatientLevelPrediction"
  )

  error <- expect_error(
    pythonImportError(simpleError("No module named torch")),
    "Original error: No module named torch"
  )
  expect_null(error$call)
})

test_that("estimator settings are created and validated in R", {
  estimator <- setEstimator(
    learningRate = 0.001,
    weightDecay = 0.01,
    batchSize = 32,
    epochs = 2,
    seed = 42
  )

  expect_equal(estimator$learningRate, 0.001)
  expect_equal(estimator$batchSize, 32)
  expect_equal(estimator$seed, 42)
  expect_error(setEstimator(batchSize = 0), "needs to be")
  expect_error(
    setEstimator(batchSize = 10, accumulationSteps = 3),
    "divisible"
  )
  # vector batchSize with accumulationSteps validates all combinations
  tunedBatch <- setEstimator(batchSize = c(128, 256), accumulationSteps = 2, seed = 42)
  expect_equal(tunedBatch$paramsToTune$estimator.batchSize, c(128, 256))
  expect_error(
    setEstimator(batchSize = c(128, 129), accumulationSteps = 2),
    "divisible"
  )
  expect_error(
    setEstimator(learningRate = c("auto", "invalid")),
    "Learning rate should be"
  )
  expect_error(
    setTransformer(
      temporal = TRUE,
      temporalSettings = list(maxSequenceLength = c("max", "other"))
    ),
    "maxSequenceLength must be"
  )
  expect_error(
    setTransformer(
      temporal = TRUE,
      temporalSettings = list(truncation = c("tail", "head"))
    ),
    "Only truncation method 'tail'"
  )
})

test_that("model constructors create PLP model settings in R", {
  estimator <- setEstimator(learningRate = 0.001, seed = 42)

  mlp <- setMultiLayerPerceptron(
    numLayers = 1,
    sizeHidden = 16,
    dropout = 0.1,
    sizeEmbedding = 8,
    estimatorSettings = estimator
  )
  resnet <- setResNet(
    numLayers = 1,
    sizeHidden = 16,
    hiddenFactor = 1,
    residualDropout = 0.1,
    hiddenDropout = 0.1,
    sizeEmbedding = 8,
    estimatorSettings = estimator
  )
  transformer <- setTransformer(
    numBlocks = 1,
    dimToken = 8,
    numHeads = 2,
    dimHidden = 16,
    estimatorSettings = estimator
  )
  realMlp <- setRealMLP(
    numLayers = 1,
    sizeHidden = 16,
    sizeEmbedding = 8
  )

  expect_s3_class(mlp, "modelSettings")
  expect_s3_class(resnet, "modelSettings")
  expect_s3_class(transformer, "modelSettings")
  expect_s3_class(realMlp, "modelSettings")
  expect_equal(mlp$settings$modelClass, "MultiLayerPerceptron")
  expect_equal(resnet$settings$modelClass, "ResNet")
  expect_equal(transformer$settings$modelClass, "Transformer")
  expect_equal(realMlp$settings$modelClass, "RealMLP")
})

test_that("default and temporal model settings are available without Python", {
  defaultResnet <- setResNet()
  defaultTransformer <- setTransformer()
  temporalTransformer <- setTransformer(
    temporal = TRUE,
    temporalSettings = list(
      positionalEncoding = "SinusoidalPE",
      maxSequenceLength = 128,
      truncation = "tail",
      timeTokens = TRUE
    )
  )

  expect_equal(defaultResnet$param$numLayers, 6)
  expect_equal(defaultTransformer$param$numBlocks, 3)
  expect_equal(
    temporalTransformer$settings$temporalSettings$maxSequenceLength,
    128L
  )
})

test_that("an unknown init strategy is an error", {
  skip_if_no_python()
  createInitStrategy <- importModule("InitStrategy")$create_init_strategy
  expect_error(createInitStrategy(list(name = "nope")), "Unknown init strategy 'nope'")
  expect_equal(
    class(createInitStrategy(NULL))[[1]],
    "InitStrategy.DefaultInitStrategy"
  )
})

test_that("Python-backed settings reject missing model files before import", {
  missingPath <- tempfile("missing-deep-plp-model")

  expect_error(setFinetuner(missingPath), "does not exist")
  expect_error(setCustomEmbeddingModel(missingPath), "does not exist")
})

test_that("batched matrix multiplication does not crash (#191)", {
  skip_if_no_python()

  result <- torch$bmm(torch$randn(4L, 16L, 32L), torch$randn(4L, 32L, 16L))

  expect_equal(result$shape[0], 4L)
  expect_equal(result$shape[1], 16L)
  expect_equal(result$shape[2], 16L)
})

test_that("a message reports when torch was imported without RTLD_DEEPBIND", {
  skip_if_no_python()
  skip_if_not(reticulate::py_has_attr(reticulate::import("os"), "RTLD_DEEPBIND"))
  # Ensure torch was initialized through DPLP even if this test runs standalone
  invisible(torch$`__name__`)
  importedTorch <- reticulate::import("torch")
  marker <- "_dplp_deepbind"
  expect_true(reticulate::py_has_attr(importedTorch, marker))
  expect_no_message(.importTorchWithDeepBind())

  builtins <- reticulate::import_builtins()
  builtins$delattr(importedTorch, marker)
  on.exit(builtins$setattr(importedTorch, marker, TRUE), add = TRUE)
  expect_message(.importTorchWithDeepBind(), "could not be applied")
})

test_that("setEstimator turns on the output bias initialization by default", {
  settings <- setEstimator(seed = 1)
  expect_true(settings$initOutputBias)
  expect_false(setEstimator(seed = 1, initOutputBias = FALSE)$initOutputBias)
  expect_error(setEstimator(seed = 1, initOutputBias = "yes"), "initOutputBias is wrong class", fixed = TRUE)
  expect_named(camelCaseToSnakeCaseNames(list(initOutputBias = TRUE)), "init_output_bias")
})

test_that("setEstimator checks the gradient clipping and deterministic settings", {
  settings <- setEstimator(seed = 1)
  expect_null(settings$gradClipNorm)
  expect_false(settings$deterministic)
  settings <- setEstimator(seed = 1, gradClipNorm = 1, deterministic = TRUE)
  expect_equal(settings$gradClipNorm, 1)
  expect_true(settings$deterministic)
  # several values are tuned like other estimator settings
  expect_equal(
    setEstimator(seed = 1, gradClipNorm = c(1, 5))$paramsToTune,
    list(estimator.gradClipNorm = c(1, 5))
  )
  for (gradClipNorm in list(0, -1, NA_real_, Inf)) {
    expect_error(
      setEstimator(seed = 1, gradClipNorm = gradClipNorm),
      "gradClipNorm must be NULL or positive numbers"
    )
  }
  expect_error(setEstimator(seed = 1, gradClipNorm = "1"), "gradClipNorm is wrong class", fixed = TRUE)
  for (deterministic in list(NA, c(TRUE, FALSE))) {
    expect_error(
      setEstimator(seed = 1, deterministic = deterministic),
      "deterministic must be TRUE or FALSE"
    )
  }
  expect_named(
    camelCaseToSnakeCaseNames(list(gradClipNorm = 1, deterministic = TRUE)),
    c("grad_clip_norm", "deterministic")
  )
})

test_that("model settings reject dropout outside [0, 1)", {
  expect_error(setMultiLayerPerceptron(dropout = c(-1, 0.5)), "dropout needs to be >= 0")
  expect_error(setMultiLayerPerceptron(dropout = 1), "dropout needs to be < 1")
  expect_error(setResNet(hiddenDropout = c(0.1, 1)), "hiddenDropout needs to be < 1")
  expect_error(setTransformer(ffnDropout = 1), "ffnDropout needs to be < 1")
  expect_error(setRealMLP(dropout = 1.5), "dropout needs to be < 1")
})
