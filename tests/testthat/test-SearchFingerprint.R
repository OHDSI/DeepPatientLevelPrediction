# The fingerprint with which PatientLevelPrediction resumes an interrupted
# hyperparameter search only for the same data and settings.

test_that("the data fingerprint does not depend on the chunk size", {
  skip_if_no_python()
  data <- createMockData()
  withr::defer(Andromeda::close(data))
  dataset <- createDataset(data, createMockLabels())
  expect_identical(dataset$fingerprint(chunk_rows = 1L), dataset$fingerprint())
  expect_identical(dataset$fingerprint(chunk_rows = 3L), dataset$fingerprint())
})

test_that("the fingerprint leaves out the device and a generated seed", {
  skip_if_no_python()
  data <- createMockData()
  withr::defer(Andromeda::close(data))
  labels <- createMockLabels()
  dataMatrix <- deepData(createDataset(data, labels))
  fingerprint <- function(...) {
    settings <- setMultiLayerPerceptron(
      numLayers = 1, sizeHidden = 4, dropout = 0, sizeEmbedding = 4,
      estimatorSettings = setEstimator(learningRate = 0.01, ...)
    )$settings
    rlang::hash(fingerprintDeepData(dataMatrix, labels, settings))
  }
  base <- fingerprint(seed = NULL, device = "cpu")
  # a seed drawn because none was given, and the device, don't matter
  expect_identical(fingerprint(seed = NULL, device = function() "cpu"), base)
  # settings that change what is trained do
  expect_false(identical(fingerprint(seed = 1), fingerprint(seed = 2)))
  expect_false(identical(fingerprint(seed = NULL, weightDecay = 1e-3), base))
  expect_identical(fingerprint(seed = 1), fingerprint(seed = 1))
  # PatientLevelPrediction can fingerprint what the hook returns
  fingerprintValue <- getFromNamespace("fingerprintValue", "PatientLevelPrediction")
  expect_no_error(fingerprintValue(
    fingerprintDeepData(dataMatrix, labels, createMockSettings()$settings),
    "the model's fingerprint"
  ))
})

test_that("Python objects in the settings are described by their state", {
  skip_if_no_python()
  reticulate::py_run_string(paste(
    "class FingerprintedSetting:",
    "    def __init__(self, size):",
    "        self.size = size",
    sep = "\n"
  ))
  main <- reticulate::import_main()
  small <- normalizeForFingerprint(list(setting = main$FingerprintedSetting(1L)))
  large <- normalizeForFingerprint(list(setting = main$FingerprintedSetting(2L)))
  # the repr of an instance holds its address, which differs between sessions
  expect_false(any(grepl(" at 0x", small$setting)))
  expect_false(identical(small, large))
  expect_identical(
    small,
    normalizeForFingerprint(list(setting = main$FingerprintedSetting(1L)))
  )
  # a class is described by its name
  expect_length(normalizeForFingerprint(main$FingerprintedSetting), 1)
})

test_that("files read during training are identified by their contents", {
  modelFile <- withr::local_tempfile(lines = "weights 1")
  embeddingFile <- withr::local_tempfile(lines = "embeddings 1")
  settings <- list(
    finetuneModelPath = modelFile,
    initStrategy = list(name = "customEmbedding", embeddingFile = embeddingFile)
  )
  first <- describeInputFiles(settings)
  expect_length(first, 2)

  writeLines("weights 2", modelFile)
  second <- describeInputFiles(settings)
  expect_false(identical(second[1], first[1]))
  expect_identical(second[2], first[2])

  writeLines("embeddings 2", embeddingFile)
  expect_false(identical(describeInputFiles(settings)[2], first[2]))
  expect_length(describeInputFiles(list()), 0)

  # v1 saved-model directory: hashes both metadata.json and weights.pt
  v1Dir <- withr::local_tempdir()
  writeLines('{"format_version": 1}', file.path(v1Dir, "metadata.json"))
  writeLines("weights v1", file.path(v1Dir, "weights.pt"))
  v1Settings <- list(finetuneModelPath = v1Dir)
  v1First <- describeInputFiles(v1Settings)
  expect_length(v1First, 2)

  writeLines('{"format_version": 1, "changed": true}', file.path(v1Dir, "metadata.json"))
  v1MetaChanged <- describeInputFiles(v1Settings)
  expect_false(identical(v1MetaChanged[1], v1First[1]))
  expect_identical(v1MetaChanged[2], v1First[2])

  writeLines("weights v2", file.path(v1Dir, "weights.pt"))
  v1WeightsChanged <- describeInputFiles(v1Settings)
  expect_false(identical(v1WeightsChanged[2], v1First[2]))
})

test_that("an interrupted search without a seed resumes where it stopped", {
  skip_if_no_python()
  # The stand-ins record what they fit in an option, so that they capture no
  # values, which PatientLevelPrediction's fingerprint of the hooks would see.
  withr::local_options(dplp.test.fitted = NULL, dplp.test.interrupt = TRUE)
  train <- function(dataMatrix, labels, hyperParameters, settings) {
    if (isTRUE(getOption("dplp.test.interrupt")) && hyperParameters$sizeHidden == 8) {
      stop("interrupted")
    }
    options(dplp.test.fitted = c(getOption("dplp.test.fitted"), hyperParameters$sizeHidden))
    list(sizeHidden = hyperParameters$sizeHidden)
  }
  predict <- function(plpModel, data, cohort) {
    cohort$value <- 0.5
    cohort
  }
  analysisPath <- withr::local_tempdir()
  run <- function(settings) {
    quietly(testthat::with_mocked_bindings(
      PatientLevelPrediction::fitPlp(
        simTrainData$Train, settings, analysisId = "resume", analysisPath = analysisPath
      ),
      trainDeepEstimator = train,
      predictDeepEstimator = predict
    ))
  }
  # a new seed is drawn every time the settings are created
  first <- withr::with_seed(1, setMultiLayerPerceptron(
    numLayers = 1, sizeHidden = c(4, 8), dropout = 0, sizeEmbedding = 4,
    estimatorSettings = setEstimator(learningRate = 0.01, epochs = 1, seed = NULL)
  ))
  second <- withr::with_seed(2, setMultiLayerPerceptron(
    numLayers = 1, sizeHidden = c(4, 8), dropout = 0, sizeEmbedding = 4,
    estimatorSettings = setEstimator(learningRate = 0.01, epochs = 1, seed = NULL)
  ))
  expect_false(identical(first$settings$seed, second$settings$seed))

  expect_error(run(first), "interrupted")
  folds <- length(unique(simTrainData$Train$folds$index))
  expect_equal(getOption("dplp.test.fitted"), rep(4, folds))
  expect_length(list.files(file.path(analysisPath, "hyperparameterSearch")), 1)

  options(dplp.test.fitted = NULL, dplp.test.interrupt = FALSE)
  fitted <- run(second)
  # the finished candidate is not fitted again: the second run fits the other
  # candidate in each fold, and then the final model
  expect_equal(sum(getOption("dplp.test.fitted") == 8), folds + (fitted$model$sizeHidden == 8))
  expect_equal(sum(getOption("dplp.test.fitted") == 4), as.numeric(fitted$model$sizeHidden == 4))
})
