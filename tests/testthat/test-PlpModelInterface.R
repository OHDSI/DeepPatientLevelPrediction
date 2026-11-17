# PatientLevelPrediction's model interface: the model settings, the hooks that
# PatientLevelPrediction calls, and recovery from a candidate that runs out of
# memory.

test_that("model settings are in PatientLevelPrediction's layout", {
  settings <- setResNet(
    numLayers = 1:2, sizeHidden = 8, hiddenFactor = 1, residualDropout = 0,
    hiddenDropout = 0, sizeEmbedding = 8,
    estimatorSettings = setEstimator(learningRate = 1e-3, weightDecay = c(0, 1e-4), seed = 1)
  )
  expect_s3_class(settings, "modelSettings")
  expect_null(settings$fitFunction)
  expect_equal(settings$param$numLayers, 1:2)
  expect_equal(settings$param$estimator.weightDecay, c(0, 1e-4))
  expect_equal(settings$settings$modelType, "binary")
  expect_equal(settings$settings$modelClass, "ResNet")
  expect_equal(settings$settings$seed, 1)
  hooks <- settings$settings[c("prepareData", "train", "predict", "saveType")]
  for (hook in hooks) {
    expect_true(is.function(getExportedValue(
      "DeepPatientLevelPrediction", sub(".*::", "", hook)
    )))
  }
  expect_length(PatientLevelPrediction::listCartesian(settings$param), 4)
})

test_that("the deprecated search arguments still draw a random search", {
  expect_warning(
    settings <- setMultiLayerPerceptron(
      numLayers = 1:4, sizeHidden = c(4, 8), randomSample = 3, randomSampleSeed = 1
    ),
    "`hyperParamSearch`, `randomSample` and `randomSampleSeed` are deprecated"
  )
  # PatientLevelPrediction fits drawn candidates as they are
  expect_length(settings$param, 3)
  expect_null(names(settings$param))
  expect_equal(
    settings$param,
    suppressWarnings(setMultiLayerPerceptron(
      numLayers = 1:4, sizeHidden = c(4, 8), randomSample = 3, randomSampleSeed = 1
    ))$param
  )
  # more samples than combinations use each combination once
  expect_length(suppressWarnings(setMultiLayerPerceptron(
    numLayers = 1:2, hyperParamSearch = "random", randomSample = 100
  ))$param, 2)
  grid <- suppressWarnings(setMultiLayerPerceptron(numLayers = 1:2, hyperParamSearch = "grid"))
  expect_equal(grid$param$numLayers, 1:2)
  expect_error(
    suppressWarnings(setMultiLayerPerceptron(hyperParamSearch = "rnadom")),
    "hyperParamSearch has incorrect value"
  )
})

test_that("settings with very many combinations give a warning", {
  expect_warning(
    setResNet(
      numLayers = 1:8, sizeHidden = 2^(6:10), hiddenFactor = 1:4,
      residualDropout = seq(0, 0.5, 0.05)
    ),
    "1,760 hyperparameter combinations"
  )
  expect_no_warning(setResNet(numLayers = 1:8, sizeHidden = 2^(6:10)))
})

test_that("the prepared data selects rows like a matrix", {
  skip_if_no_python()
  dataset <- reticulate::r_to_py(as.list(1:10))
  data <- deepData(dataset)
  expect_length(data, 10)
  part <- data[c(rep(TRUE, 5), rep(FALSE, 5)), , drop = FALSE]
  expect_equal(part$rows, 1:5)
  expect_equal(part[c(FALSE, TRUE, FALSE, TRUE, FALSE)]$rows, c(2L, 4L))
  expect_length(part, 5)
})

test_that("the held-out rows are a stratified fraction of the training rows", {
  outcomes <- rep(c(0, 1), times = c(90, 10))
  holdout <- holdoutRows(outcomes, fraction = 0.1, seed = 1)
  expect_equal(sum(holdout & outcomes == 1), 1)
  expect_equal(sum(holdout & outcomes == 0), 9)
  expect_identical(holdout, holdoutRows(outcomes, fraction = 0.1, seed = 1))
  expect_false(identical(holdout, holdoutRows(outcomes, fraction = 0.1, seed = 2)))
  # each outcome with two patients or more is in both parts
  rare <- holdoutRows(rep(c(0, 1), times = c(20, 3)), fraction = 0.1, seed = 1)
  expect_equal(sum(rare[21:23]), 1)
  expect_equal(sum(rare[1:20]), 2)
  # at least one row, and never all of them
  expect_equal(sum(holdoutRows(c(0, 0, 1), fraction = 0.1, seed = 1)), 1)
  expect_error(holdoutRows(1, fraction = 0.5, seed = 1), "too small")
})

test_that("a candidate becomes model parameters and estimator settings", {
  settings <- setTransformer(
    dimToken = 8, numHeads = 2, dimHidden = NULL, dimHiddenRatio = c(1.5, 2),
    estimatorSettings = setEstimator(learningRate = 1e-3, weightDecay = c(0, 1e-4))
  )
  expect_equal(settings$param$dimHiddenRatio, c(1.5, 2))
  parameters <- estimatorParameters(
    list(dimToken = 8, numHeads = 2, dimHiddenRatio = 1.5, estimator.weightDecay = 1e-4),
    settings$settings
  )
  expect_equal(parameters$modelParameters$dimHidden, 12)
  expect_null(parameters$modelParameters$dimHiddenRatio)
  expect_equal(parameters$modelParameters$modelType, "Transformer")
  expect_equal(parameters$estimatorSettings$weightDecay, 1e-4)
  expect_false("estimator.weightDecay" %in% names(parameters$modelParameters))

  realMlp <- completeModelParameters(list(
    paperMode = TRUE, tokenAggregation = "auto", featureScaleMode = "auto"
  ))
  expect_equal(realMlp$tokenAggregation, "sum")
  expect_equal(realMlp$featureScaleMode, "scalar")
  expect_equal(
    completeModelParameters(list(paperMode = FALSE, tokenAggregation = "auto"))$tokenAggregation,
    "mean"
  )
})

test_that("setEstimator checks the holdout and deprecates trainValidationSplit", {
  expect_equal(setEstimator()$holdoutFraction, 0.1)
  expect_equal(setEstimator(holdoutFraction = 0.2)$holdoutFraction, 0.2)
  for (fraction in list(0, 1, -0.1, c(0.1, 0.2), NA_real_)) {
    expect_error(setEstimator(holdoutFraction = fraction), "between 0 and 1")
  }
  expect_warning(
    setEstimator(trainValidationSplit = TRUE),
    "`trainValidationSplit` is deprecated"
  )
})

test_that("memory cleanup leaves tensors that are still in use intact", {
  skip_if_no_python()
  importModule("gpu_memory_cleanup")
  # Pretend that GPU memory use stays high after garbage collection and that a
  # tensor still in use is on the GPU, which is when cleanup used to free the
  # storage of every tensor it found.
  result <- reticulate::py_run_string("
def cleanup_with_high_memory_use():
    import warnings
    import torch
    import gpu_memory_cleanup as cleanup

    live = torch.arange(4.0)
    saved = {name: getattr(torch.cuda, name) for name in ('memory_allocated', 'empty_cache')}
    saved_get_tensors = getattr(cleanup, 'get_tensors', None)
    torch.cuda.memory_allocated = lambda *args, **kwargs: 4 * 1024 ** 3
    torch.cuda.empty_cache = lambda: None
    cleanup.get_tensors = lambda gpu_only=True: iter([live])
    try:
        # warnings from the cleanup code are beside the point here
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            cleanup.memory_cleanup()
    finally:
        for name, value in saved.items():
            setattr(torch.cuda, name, value)
        if saved_get_tensors is None:
            del cleanup.get_tensors
        else:
            cleanup.get_tensors = saved_get_tensors
    return live.untyped_storage().nbytes() // live.element_size()

remaining = cleanup_with_high_memory_use()
", local = TRUE)
  expect_equal(result$remaining, 4)
})

test_that("a candidate that runs out of memory is freed and skipped", {
  skip_if_no_python()
  reticulate::py_run_string("
import gc
import weakref
import torch

failed_models = []

def run_out_of_memory():
    model = torch.nn.Linear(2, 1)  # stands in for a model on the GPU
    failed_models.append(weakref.ref(model))
    raise torch.OutOfMemoryError('CUDA out of memory. Tried to allocate 2.00 GiB')

def failed_model_freed():
    gc.collect()
    return failed_models[-1]() is None

def fail_otherwise():
    raise ValueError('not a memory problem')
")
  main <- reticulate::import_main()
  data <- createMockData()
  withr::defer(Andromeda::close(data))
  labels <- createMockLabels()
  dataset <- deepData(createDataset(data, labels))
  settings <- createMockSettings()$settings
  train <- function() {
    trainDeepEstimator(dataset, labels, list(numLayers = 1, sizeHidden = 4), settings)
  }
  expect_error(
    testthat::with_mocked_bindings(
      train(),
      fitEstimatorOnRows = function(...) main$run_out_of_memory()
    ),
    class = "plpCandidateError"
  )
  expect_true(main$failed_model_freed())
  expect_error(
    testthat::with_mocked_bindings(
      train(),
      fitEstimatorOnRows = function(...) main$fail_otherwise()
    ),
    "not a memory problem",
    fixed = TRUE
  )
})

test_that("PatientLevelPrediction fits the models and records its settings", {
  skip_if_no_python()
  metric <- PatientLevelPrediction::createTuningMetric(
    fun = function(prediction) 1, maximize = FALSE, name = "constant"
  )
  fitted <- quietly(PatientLevelPrediction::fitPlp(
    simTrainData$Train,
    modelSettings = setMultiLayerPerceptron(
      numLayers = 1, sizeHidden = c(4, 8), dropout = 0, sizeEmbedding = 8,
      estimatorSettings = quickEstimator()
    ),
    hyperparameterSettings = PatientLevelPrediction::createHyperparameterSettings(
      tuningMetric = metric, validation = "trainValidation"
    ),
    analysisId = "design",
    analysisPath = withr::local_tempdir()
  ))
  expect_equal(fitted$modelDesign$hyperparameterSettings$tuningMetric$name, "constant")
  expect_length(fitted$trainDetails$hyperParamSearch, 2)
  expect_setequal(
    unique(fitted$prediction$evaluationType),
    c("Train", "TrainValidation")
  )
  expect_equal(attr(fitted, "modelType"), "binary")
})

test_that("fitEstimator() is deprecated and fits through PatientLevelPrediction", {
  skip_if_no_python()
  expect_warning(
    fitted <- quietly(fitEstimator(
      simTrainData$Train,
      modelSettings = setMultiLayerPerceptron(
        numLayers = 1, sizeHidden = 4, dropout = 0, sizeEmbedding = 4,
        estimatorSettings = quickEstimator()
      ),
      analysisId = "deprecated",
      analysisPath = withr::local_tempdir()
    )),
    "`fitEstimator()` is deprecated",
    fixed = TRUE
  )
  expect_s3_class(fitted, "plpModel")
})
