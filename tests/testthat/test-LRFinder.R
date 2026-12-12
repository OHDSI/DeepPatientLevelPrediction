skip_if_no_python()

resNet <- importModule("ResNet")$ResNet

test_that("LR scheduler that changes per batch works", {
  model <- resNet(
    feature_info = simDataset$get_feature_info(),
    size_embedding = 32L, size_hidden = 64L,
    num_layers = 1L, hidden_factor = 1L
  )
  optimizer <- torch$optim$AdamW(model$parameters(), lr = 1e-7)


  exponentialSchedulerPerBatch <- importModule("LrFinder")$ExponentialSchedulerPerBatch
  scheduler <- exponentialSchedulerPerBatch(optimizer,
    end_lr = 1e-2,
    num_iter = 5
  )
  expect_equal(scheduler$last_epoch, 0)
  expect_equal(scheduler$optimizer$param_groups[[1]]$lr, 1e-7)

  for (i in 1:5) {
    optimizer$step()
    scheduler$step()
  }

  expect_equal(scheduler$last_epoch, 5)
  expect_equal(
    scheduler$optimizer$param_groups[[1]]$lr,
    (1e-7 * (0.01 / 1e-7)^(5 / 4))
  )
})


test_that("LR finder works", {
  estimatorSettings <- setEstimator(
    batchSize = 32L,
    seed = 42
  )
  modelParameters <- list(
    feature_info = simDataset$get_feature_info(),
    size_embedding = 32L,
    size_hidden = 64L,
    num_layers = 1L,
    hidden_factor = 1L,
    modelType = "ResNet"
  )
  estimatorSettings <- estimatorSettings
  lrSettings <- list(
    minLr = 1e-8,
    maxLr = 0.01,
    numLr = 20L,
    divergenceThreshold = 1.1
  )
  # initial LR should be the minLR
  parameters <- list(
    modelParameters = modelParameters,
    estimatorSettings = estimatorSettings
  )
  lr <- getLR(
    parameters = parameters,
    lrSettings = lrSettings,
    dataset = simDataset
  )
  tol <- 1e-10
  expect_lte(lr, 0.01 + tol)
  expect_gte(lr, 1e-08 - tol)

  # following the LR finder, the actual training should use the LR found
  modelSettings <- setResNet(
    numLayers = 1, sizeHidden = 16, hiddenFactor = 1,
    residualDropout = 0, hiddenDropout = 0,
    sizeEmbedding = 16, setEstimator(
      epochs = 1,
      learningRate = "auto"
    )
  )
  results <- quietly(PatientLevelPrediction::fitPlp(
    simTrainData$Train,
    modelSettings,
    analysisId = 1,
    analysisPath = withr::local_tempdir()
  ))
  # the final model starts from the rate the finder chose, not the default
  expect_false(isTRUE(all.equal(results$model$base_learning_rate, 3e-4)))
})

test_that("RealMLP fits with a learning rate the finder chose", {
  modelSettings <- setRealMLP(
    numLayers = 1L, sizeHidden = 8L, sizeEmbedding = 8L,
    estimatorSettings = setEstimator(
      learningRate = "auto", epochs = 2L, batchSize = 128L, seed = 42L,
      scheduler = NULL, earlyStopping = NULL, metric = "loss"
    )
  )
  results <- quietly(PatientLevelPrediction::fitPlp(
    simTrainData$Train, modelSettings,
    analysisId = 1, analysisPath = withr::local_tempdir()
  ))
  expect_false(isTRUE(all.equal(results$model$base_learning_rate, 2e-3)))
  expect_equal(nrow(results$prediction[results$prediction$evaluationType == "Train", ]),
               nrow(simTrainData$Train$labels))
})

test_that("LR finder works with device specified by a function", {
  deviceFun <- function() {
    dev <- "cpu"
    dev
  }
  modelParameters <-
    list(
      feature_info = simDataset$get_feature_info(),
      size_embedding = 8L,
      size_hidden = 16L,
      num_layers = 1L,
      hidden_factor = 1L,
      modelType = "ResNet"
    )
  estimatorSettings <- setEstimator(
    batchSize = 32L,
    seed = 42,
    device = deviceFun
  )
  lrSettings <- list(
    minLr = 1e-6,
    maxLr = 0.03,
    numLr = 20L,
    divergenceThreshold = 1.1
  )
  parameters <- list(
    modelParameters = modelParameters,
    estimatorSettings = estimatorSettings
  )
  lr <- getLR(
    parameters = parameters,
    lrSettings = lrSettings,
    dataset = simDataset
  )

  tol <- 1e-8
  expect_lte(lr, 0.03 + tol)
  expect_gte(lr, 1e-6 - tol)
})

test_that("an automatic learning rate only sees the rows the model is fitted on", {
  skip_if_no_python()
  data <- createMockData()
  withr::defer(Andromeda::close(data))
  labels <- createMockLabels()
  settings <- createMockSettings(learningRate = "auto")
  # the rows of the folds a candidate is trained on
  training <- labels$index != 1
  dataset <- deepData(createDataset(data, labels))[training]
  searched <- NULL
  quietly(testthat::with_mocked_bindings(
    trainDeepEstimator(dataset, labels[training, ], firstCandidate(settings), settings$settings),
    getLR = function(parameters, dataset, lrSettings = NULL) {
      searched <<- sort(unlist(dataset$indices))
      0.01
    }
  ))
  holdout <- holdoutRows(labels$outcomeCount[training], 0.1, settings$settings$seed)
  # 0-based rows of the training folds that are not held out
  expect_equal(searched, which(training)[!holdout] - 1L)
})

test_that("the learning rate finder clears gradients between trials", {
  skip_if_no_python()
  toy <- toyPython()
  estimator <- toy$toy_estimator(
    importModule("Estimator")$Estimator, optimizer = torch$optim$AdamW,
    weight_decay = 0
  )
  finder <- importModule("LrFinder")$LrFinder(
    estimator, lr_settings = list(num_lr = 2L, min_lr = 0.01, max_lr = 0.1)
  )
  dataset <- toy$ToyData(c(1, 1), c(1, 1))
  finder$get_lr(dataset)
  # after the last trial the gradient has been cleared
  expect_null(estimator$model$weight$grad)
})

test_that("the learning rate finder handles an early loss minimum", {
  skip_if_no_python()
  suggest <- importModule("LrFinder")$suggest_lr_index
  # The smallest loss is at python index `minimum`. Before it, the steepest decrease is
  # from the first to the second step. After it, a steeper drop that stays above the
  # minimum would be picked by a search that runs past the minimum.
  lossesWithMinimumAt <- function(minimum, n = 30) {
    descent <- if (minimum == 1) 1 else seq(4, 1, length.out = minimum)
    after <- c(seq(2, 20, length.out = 5), 1.5, seq(3, 9, length.out = n - minimum - 7))
    torch$tensor(c(10, descent, after))
  }
  # minima at the 4th and 5th step left no losses to search and argmin failed
  expect_equal(suggest(lossesWithMinimumAt(4L), 5L), 0L)
  expect_equal(suggest(lossesWithMinimumAt(5L), 5L), 0L)
  # minima at the 1st to 3rd step wrapped around to the end of the search
  for (minimum in 1:3) {
    expect_lt(suggest(lossesWithMinimumAt(minimum), 5L), minimum)
  }
  # a later minimum keeps the margin of min_factor steps
  losses <- torch$tensor(c(10, 9, 8, 7, 6, 2, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 3, 5))
  expect_equal(suggest(losses, 5L), 4L)
  expect_equal(suggest(torch$tensor(c(1, 2, 3)), 5L), 0L)
})

test_that("the learning rate finder scopes determinism and handles small datasets with accumulation", {
  skip_if_no_python()
  toy <- toyPython()
  Estimator <- importModule("Estimator")$Estimator
  LrFinder <- importModule("LrFinder")$LrFinder

  detCheck <- reticulate::py_run_string("
def run_lr_finder_check(estimator_cls, lr_finder_cls, toy_model_cls, toy_data_cls):
    import torch
    observed = {}
    class ObservingModel(toy_model_cls):
        def forward(self, x):
            observed['det'] = torch.are_deterministic_algorithms_enabled()
            return super().forward(x)
    est = estimator_cls(
        ObservingModel,
        {
            'model_parameters': {},
            'estimator_settings': dict(
                device='cpu', find_lr=False, learning_rate=0.1, batch_size=8,
                accumulation_steps=2, epochs=1, optimizer=torch.optim.SGD,
                criterion=torch.nn.BCEWithLogitsLoss, metric='loss',
                deterministic=True, verbose=False
            ),
        },
    )
    # Dataset smaller than batch_size (5 < 8) with accumulation_steps = 2
    data = toy_data_cls([1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 1.0, 0.0, 1.0, 0.0])
    finder = lr_finder_cls(est, lr_settings={'num_lr': 3, 'min_lr': 0.01, 'max_lr': 0.1})
    lr = finder.get_lr(data)
    return {
        'lr': lr,
        'det_during': observed.get('det', False),
        'det_after': torch.are_deterministic_algorithms_enabled(),
        'batch_size_after': est.batch_size,
    }
", local = TRUE)

  torch$use_deterministic_algorithms(FALSE)
  res <- detCheck$run_lr_finder_check(Estimator, LrFinder, toy$ToyModel, toy$ToyData)
  expect_true(is.finite(res$lr))
  expect_true(res$det_during)
  expect_false(res$det_after)
  expect_equal(res$batch_size_after, 8L)
})
