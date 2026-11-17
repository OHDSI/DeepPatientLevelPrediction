skip_if_no_python()

# fitting the model saves it to simFitEstimatorPath/plpModel
force(simFitEstimatorResults)

fineTunerSettings <- setFinetuner(
  modelPath = file.path(simFitEstimatorPath, "plpModel"),
  estimatorSettings = setEstimator(device = "cpu",
                                   learningRate = 3e-4,
                                   batchSize = 128,
                                   epochs = 1)
)

plpModel <- PatientLevelPrediction::loadPlpModel(file.path(simFitEstimatorPath,
                                                           "plpModel"))
modelClass <- plpModel$modelDesign$modelSettings$settings$modelClass

test_that("Finetuner settings work", {
  expect_equal(fineTunerSettings$param$modelPath,
               file.path(simFitEstimatorPath, "plpModel"))
  expect_equal(fineTunerSettings$settings$estimatorSettings$device, "cpu")
  expect_equal(fineTunerSettings$settings$estimatorSettings$batchSize, 128)
  expect_equal(fineTunerSettings$settings$estimatorSettings$epochs, 1)  
  expect_equal(fineTunerSettings$settings$train, "DeepPatientLevelPrediction::trainDeepEstimator")
  expect_equal(fineTunerSettings$settings$saveType, "DeepPatientLevelPrediction::saveLoadDeepEstimator")
  expect_equal(fineTunerSettings$settings$modelClass, modelClass)
  expect_equal(class(fineTunerSettings), "modelSettings")
  expect_equal(
    fineTunerSettings$settings$sourceModelPath,
    normalizePath(file.path(simFitEstimatorPath, "plpModel"))
  )
  # estimator settings with several values are tuned, as for the other models
  tunedSettings <- setFinetuner(
    modelPath = file.path(simFitEstimatorPath, "plpModel"),
    estimatorSettings = setEstimator(weightDecay = c(1e-4, 1e-3))
  )
  expect_equal(
    tunedSettings$param$estimator.weightDecay,
    c(1e-4, 1e-3)
  )
  expect_error(setFinetuner(modelPath = "notAPath", estimatorSettings = setEstimator()), "does not exist", fixed = TRUE)
  expect_error(setFinetuner(modelPath = simFitEstimatorPath, estimatorSettings = setEstimator()), "does not contain a model directory", fixed = TRUE)
  fakeDir <- file.path(simFitEstimatorPath, "fakeDir")
  fakeSubdir <- file.path(fakeDir, "model")
  dir.create(fakeSubdir, recursive = TRUE, showWarnings = FALSE)
  expect_error(setFinetuner(modelPath = fakeDir, estimatorSettings = setEstimator()), "does not contain a model file", fixed = TRUE)
  })

test_that("a fine-tuned model is fitted and saved", {
  fineTunerPath <- withr::local_tempdir()
  dir.create(fineTunerPath, showWarnings = FALSE)
  # index should be 70% 1 and 30% 2
  simTrainData$Test$folds <- data.frame(
    rowId = simTrainData$Test$labels$rowId,
    index = withr::with_seed(42, ifelse(runif(nrow(simTrainData$Test$labels)) < 0.7, 1, 2))
  )
  fineTunerResults <- quietly(PatientLevelPrediction::fitPlp(
    simTrainData$Test,
    modelSettings = fineTunerSettings,
    analysisId = 1,
    analysisPath = fineTunerPath
  ))
  expect_equal(nrow(fineTunerResults$covariateImportance),
               nrow(simFitEstimatorResults$covariateImportance))
  expect_equal(fineTunerResults$covariateImportance$columnId,
               simFitEstimatorResults$covariateImportance$columnId)
  expect_equal(fineTunerResults$covariateImportance$covariateId,
               simFitEstimatorResults$covariateImportance$covariateId)
  
  saved <- PatientLevelPrediction::savePlpModel(
    fineTunerResults, file.path(fineTunerPath, "plpModel")
  )
  fineTunedModel <- torch$load(file.path(saved, "model", "DeepEstimatorModel.pt"),
                               weights_only = FALSE)
  expect_equal(fineTunedModel$estimator_settings$finetune_model_path, 
               normalizePath(file.path(simFitEstimatorPath, "plpModel", "model",
                         "DeepEstimatorModel.pt")))
  expect_equal(fineTunedModel$estimator_settings$init_strategy, list(name = "finetune"))
  expect_equal(fineTunedModel$model_parameters$model_type,
               simFitEstimatorResults$modelDesign$modelSettings$settings$modelClass)
})
