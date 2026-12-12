# DPLP's side of the contract with PatientLevelPrediction: fitPlp() calls
# DPLP's fit function, savePlpModel() and loadPlpModel() round-trip its model
# directory, and predictPlp() calls its prediction function, which must
# reproduce the predictions made when the model was fitted. Splitting,
# preprocessing and evaluation are PLP's and are not tested here. Uses the
# simulated fixtures, so it needs Python but no database.

quickMlp <- function() {
  setMultiLayerPerceptron(
    numLayers = 1, sizeHidden = 8, dropout = 0, sizeEmbedding = 8,
    estimatorSettings = quickEstimator()
  )
}

# Fits with fitPlp() on the training data, saves and loads the model, and
# predicts the whole population with the loaded model.
roundTrip <- function(modelSettings, analysisId, trainData = simTrainData$Train,
                      plpData = simPlpData, population = simPopulation) {
  directory <- tempfile(analysisId)
  dir.create(directory)
  withr::defer(
    unlink(directory, recursive = TRUE, force = TRUE),
    envir = testthat::teardown_env()
  )
  fitted <- quietly(PatientLevelPrediction::fitPlp(
    trainData = trainData,
    modelSettings = modelSettings,
    analysisId = analysisId,
    analysisPath = directory
  ))
  modelPath <- file.path(directory, "savedModel")
  PatientLevelPrediction::savePlpModel(fitted, modelPath)
  loaded <- PatientLevelPrediction::loadPlpModel(modelPath)
  list(
    modelPath = modelPath,
    fitted = fitted,
    predicted = quietly(PatientLevelPrediction::predictPlp(loaded, plpData, population))
  )
}

expectSamePredictions <- function(roundTrip) {
  expect_s3_class(roundTrip$fitted, "plpModel")
  train <- roundTrip$fitted$prediction[roundTrip$fitted$prediction$evaluationType == "Train", ]
  both <- merge(
    train[, c("rowId", "value")],
    roundTrip$predicted[, c("rowId", "value")],
    by = "rowId", suffixes = c("Fitted", "Loaded")
  )
  expect_equal(nrow(both), nrow(train))
  expect_equal(both$valueLoaded, both$valueFitted, tolerance = 1e-6)
}

realMlpSettings <- function() {
  settings <- setRealMLP(numLayers = 1, sizeHidden = 8, dropout = 0, sizeEmbedding = 8)
  settings$settings$estimatorSettings$epochs <- 1L
  settings$settings$estimatorSettings$batchSize <- 64L
  settings
}

# fitted once per run, shared by the tests below
delayedAssign("roundTrips", local({
  models <- list(
    ResNet = setResNet(
      numLayers = 1, sizeHidden = 8, hiddenFactor = 1, residualDropout = 0,
      hiddenDropout = 0, sizeEmbedding = 8, estimatorSettings = quickEstimator()
    ),
    MultiLayerPerceptron = quickMlp(),
    Transformer = setTransformer(
      numBlocks = 1, dimToken = 8, dimOut = 1, numHeads = 2, attDropout = 0,
      ffnDropout = 0, dimHidden = 16, estimatorSettings = quickEstimator()
    ),
    RealMLP = realMlpSettings()
  )
  mapply(roundTrip, models, names(models), SIMPLIFY = FALSE)
}))

test_that("each model predicts the same after saving and loading", {
  skip_if_no_python()
  for (name in names(roundTrips)) {
    rt <- roundTrips[[name]]
    expectSamePredictions(rt)
    modelDir <- file.path(rt$modelPath, "model")
    expect_true(file.exists(file.path(modelDir, "metadata.json")))
    expect_true(file.exists(file.path(modelDir, "weights.pt")))
    expect_false(file.exists(file.path(modelDir, "DeepEstimatorModel.pt")))
    meta <- jsonlite::fromJSON(file.path(modelDir, "metadata.json"), simplifyVector = FALSE)
    expect_equal(meta$format_version, 1L)
    expect_equal(meta$model_class, name)
    weights <- torch$load(file.path(modelDir, "weights.pt"), weights_only = TRUE)
    expect_true(length(weights) > 0)
  }
})

test_that("custom embedding models predict without the original embeddings file", {
  skip_if_no_python()
  conceptIds <- simPlpData$covariateData$covariateRef %>%
    dplyr::filter(.data$analysisId == 102) %>%
    dplyr::pull("conceptId") %>%
    unique()
  embeddingFile <- withr::local_tempfile(fileext = ".pt")
  torch$manual_seed(42L)
  rawVec <- torch$randn(length(conceptIds), 4L)
  norms <- rawVec$norm(dim = -1L, keepdim = TRUE)$clamp(min = 1e-6)
  poincareVec <- rawVec / norms * 0.3
  torch$save(list(
    concept_ids = torch$tensor(as.array(as.integer(conceptIds)), dtype = torch$long),
    embeddings = poincareVec
  ), embeddingFile)

  for (embClass in c("CustomEmbeddings", "PoincareEmbeddings")) {
    args <- list(
      embeddingFilePath = embeddingFile,
      modelSettings = quickMlp(),
      embeddingsClass = embClass
    )
    if (embClass == "PoincareEmbeddings") {
      args$curvature <- 2.0
    }
    customSettings <- do.call(setCustomEmbeddingModel, args)
    dirPath <- withr::local_tempdir()
    fitted <- quietly(PatientLevelPrediction::fitPlp(
      trainData = simTrainData$Train,
      modelSettings = customSettings,
      analysisId = embClass,
      analysisPath = dirPath
    ))
    modelPath <- file.path(dirPath, "savedModel")
    PatientLevelPrediction::savePlpModel(fitted, modelPath)

    # Also test fine-tuning from the custom-embedding model
    ftSettings <- setFinetuner(modelPath = modelPath, estimatorSettings = quickEstimator())
    ftDir <- withr::local_tempdir()
    ftFitted <- quietly(PatientLevelPrediction::fitPlp(
      trainData = simTrainData$Train,
      modelSettings = ftSettings,
      analysisId = paste0("Finetuned", embClass),
      analysisPath = ftDir
    ))
    ftModelPath <- file.path(ftDir, "savedFinetuned")
    PatientLevelPrediction::savePlpModel(ftFitted, ftModelPath)

    if (embClass == "PoincareEmbeddings") {
      # Delete both the embeddings file AND the source model before loading & predicting
      unlink(embeddingFile)
      unlink(modelPath, recursive = TRUE)
    }

    if (dir.exists(modelPath)) {
      loaded <- PatientLevelPrediction::loadPlpModel(modelPath)
      expectSamePredictions(list(
        fitted = fitted,
        predicted = quietly(PatientLevelPrediction::predictPlp(loaded, simPlpData, simPopulation))
      ))
    }

    ftLoaded <- PatientLevelPrediction::loadPlpModel(ftModelPath)
    expectSamePredictions(list(
      fitted = ftFitted,
      predicted = quietly(PatientLevelPrediction::predictPlp(ftLoaded, simPlpData, simPopulation))
    ))
    metaText <- paste(readLines(file.path(ftModelPath, "model", "metadata.json")), collapse = "\n")
    expect_false(grepl(embeddingFile, metaText, fixed = TRUE))
    expect_false(grepl(modelPath, metaText, fixed = TRUE))
  }
})

test_that("fine-tuned models predict without the source model directory", {
  skip_if_no_python()
  # RealMLP had no reset_head() for the new output layer (#198)
  for (name in c("MultiLayerPerceptron", "RealMLP")) {
    srcCopy <- file.path(withr::local_tempdir(), "sourceModel")
    dir.create(srcCopy, recursive = TRUE)
    file.copy(list.files(roundTrips[[name]]$modelPath, full.names = TRUE), srcCopy, recursive = TRUE)

    fineTuned <- setFinetuner(
      modelPath = srcCopy,
      estimatorSettings = quickEstimator()
    )
    ftDir <- withr::local_tempdir()
    fitted <- quietly(PatientLevelPrediction::fitPlp(
      trainData = simTrainData$Train,
      modelSettings = fineTuned,
      analysisId = paste0("Finetuned", name),
      analysisPath = ftDir
    ))
    ftPath <- file.path(ftDir, "savedModel")
    PatientLevelPrediction::savePlpModel(fitted, ftPath)

    # Delete the source model before loading and predicting
    unlink(srcCopy, recursive = TRUE)
    loaded <- PatientLevelPrediction::loadPlpModel(ftPath)
    expectSamePredictions(list(
      fitted = fitted,
      predicted = quietly(PatientLevelPrediction::predictPlp(loaded, simPlpData, simPopulation))
    ))
  }
})

# simulated data turned into temporal sequences: every covariate gets one of
# 30 days before the index date
delayedAssign("simTemporal", local({
  plpData <- simulatedPlpData(n = 400)
  plpData$covariateData$covariates <- plpData$covariateData$covariates %>%
    dplyr::mutate(timeId = (.data$rowId + .data$covariateId) %% 30 + 1)
  plpData$covariateData$timeRef <- data.frame(
    timePart = "day", timeInterval = 1, sequenceStartDay = -30, sequenceEndDay = -1
  )
  population <- PatientLevelPrediction::createStudyPopulation(
    plpData, outcomeId = 3, populationSettings = simulatedPopulationSettings()
  )
  list(
    plpData = plpData,
    population = population,
    trainData = PatientLevelPrediction::splitData(
      plpData, population,
      PatientLevelPrediction::createDefaultSplitSetting(splitSeed = 42, nfold = 2)
    )
  )
}))

test_that("temporal models and temporal fine-tuners preserve preprocessing on save and load", {
  skip_if_no_python()
  temporalTransformer <- setTransformer(
    numBlocks = 1, dimToken = 8, dimOut = 1, numHeads = 2, attDropout = 0,
    ffnDropout = 0, dimHidden = 16, temporal = TRUE,
    temporalSettings = list(
      maxSequenceLength = 16,
      truncation = "tail",
      timeTokens = TRUE,
      positionalEncoding = list(name = "TemporalPE")
    ),
    estimatorSettings = quickEstimator()
  )
  rt <- roundTrip(
    temporalTransformer, "TemporalTransformer",
    trainData = simTemporal$trainData$Train,
    plpData = simTemporal$plpData,
    population = simTemporal$population
  )
  expectSamePredictions(rt)

  meta <- jsonlite::fromJSON(
    file.path(rt$modelPath, "model", "metadata.json"),
    simplifyVector = FALSE
  )
  expect_equal(meta$temporal_settings$max_sequence_length, 16L)
  expect_equal(meta$temporal_settings$truncation, "tail")
  expect_true(isTRUE(meta$temporal_settings$time_tokens))

  # Fine-tuning a temporal model inherits temporal settings and predicts without source
  srcCopy <- file.path(withr::local_tempdir(), "srcTemporal")
  dir.create(srcCopy, recursive = TRUE)
  file.copy(list.files(rt$modelPath, full.names = TRUE), srcCopy, recursive = TRUE)

  ftSettings <- setFinetuner(modelPath = srcCopy, estimatorSettings = quickEstimator())
  expect_equal(ftSettings$settings$temporalSettings$maxSequenceLength, 16L)
  expect_true(isTRUE(ftSettings$settings$temporalSettings$timeTokens))

  ftDir <- withr::local_tempdir()
  ftFitted <- quietly(PatientLevelPrediction::fitPlp(
    trainData = simTemporal$trainData$Train,
    modelSettings = ftSettings,
    analysisId = "FinetunedTemporal",
    analysisPath = ftDir
  ))
  ftPath <- file.path(ftDir, "savedTemporalFt")
  PatientLevelPrediction::savePlpModel(ftFitted, ftPath)
  unlink(srcCopy, recursive = TRUE)

  ftLoaded <- PatientLevelPrediction::loadPlpModel(ftPath)
  expectSamePredictions(list(
    fitted = ftFitted,
    predicted = quietly(PatientLevelPrediction::predictPlp(
      ftLoaded, simTemporal$plpData, simTemporal$population
    ))
  ))
})

test_that("re-saving loaded models cleans stale artifacts and handles same src/dst", {
  skip_if_no_python()
  handler <- saveLoadDeepEstimator()
  v1Dir <- file.path(roundTrips$ResNet$modelPath, "model")
  dstDir <- file.path(withr::local_tempdir(), "model")
  dir.create(dstDir, recursive = TRUE)
  writeLines("stale legacy", file.path(dstDir, "DeepEstimatorModel.pt"))

  handler$save(v1Dir, dstDir)
  expect_true(file.exists(file.path(dstDir, "metadata.json")))
  expect_true(file.exists(file.path(dstDir, "weights.pt")))
  expect_false(file.exists(file.path(dstDir, "DeepEstimatorModel.pt")))

  # Copying a legacy model over a directory that had v1 files removes v1 files
  legacySrc <- file.path(withr::local_tempdir(), "legacy")
  dir.create(legacySrc, recursive = TRUE)
  writeLines("legacy bytes", file.path(legacySrc, "DeepEstimatorModel.pt"))
  handler$save(legacySrc, dstDir)
  expect_true(file.exists(file.path(dstDir, "DeepEstimatorModel.pt")))
  expect_false(file.exists(file.path(dstDir, "metadata.json")))
  expect_false(file.exists(file.path(dstDir, "weights.pt")))

  # Re-saving to the same directory is a safe no-op
  handler$save(dstDir, dstDir)
  expect_true(file.exists(file.path(dstDir, "DeepEstimatorModel.pt")))
})

test_that("Predictor rejects corrupt v1 metadata, bad model names, and bad Poincare weights", {
  skip_if_no_python()
  predictorMod <- importModule("Predictor")

  # Malformed metadata.json fails even if DeepEstimatorModel.pt exists alongside it
  badDir <- withr::local_tempdir()
  writeLines("{not valid json", file.path(badDir, "metadata.json"))
  writeLines("unused", file.path(badDir, "DeepEstimatorModel.pt"))
  expect_error(predictorMod$Predictor$load(badDir), "Failed to read")

  # Unsupported format_version fails
  verDir <- withr::local_tempdir()
  writeLines('{"format_version": 99}', file.path(verDir, "metadata.json"))
  expect_error(predictorMod$Predictor$load(verDir), "Unsupported saved-model format_version")

  # Missing weights.pt fails
  missingWeightsDir <- withr::local_tempdir()
  writeLines(
    '{"format_version": 1, "model_class": "ResNet", "model_kwargs": {}, "feature_info": null}',
    file.path(missingWeightsDir, "metadata.json")
  )
  expect_error(predictorMod$Predictor$load(missingWeightsDir), "missing weights.pt")
  expect_error(modelArtifactFiles(missingWeightsDir), "missing weights.pt")

  # Model class lookup rejects path traversal and non-module names
  expect_error(predictorMod$resolve_model_class("../Estimator"), "Invalid model class")
  expect_error(predictorMod$resolve_model_class("NoSuchModel"), "Unknown model class")
  expect_error(predictorMod$resolve_model_class("Estimator"), "does not define an nn.Module")

  # Post-load Poincare validation rejects coordinates outside the ball
  conceptIds <- simPlpData$covariateData$covariateRef %>%
    dplyr::filter(.data$analysisId == 102) %>%
    dplyr::pull("conceptId") %>%
    unique()
  embFile <- withr::local_tempfile(fileext = ".pt")
  torch$save(list(
    concept_ids = torch$tensor(as.array(as.integer(conceptIds[1:2])), dtype = torch$long),
    embeddings = torch$full(c(2L, 4L), 0.1)
  ), embFile)
  settings <- setCustomEmbeddingModel(
    embeddingFilePath = embFile,
    modelSettings = quickMlp(),
    embeddingsClass = "PoincareEmbeddings",
    curvature = 1.0
  )
  est <- estimatorFor(settings, simDataset$get_feature_info())
  corruptDir <- withr::local_tempdir()
  est$save(corruptDir)
  sd <- torch$load(file.path(corruptDir, "weights.pt"), weights_only = TRUE)
  sd$embedding.custom_embeddings.weight[1, ] <- 2.0
  torch$save(sd, file.path(corruptDir, "weights.pt"))
  expect_error(predictorMod$Predictor$load(corruptDir), "not inside the Poincare ball")
})

test_that("Predictor handles unavailable device fallback, compiled legacy keys, legacy finetuning, and empty/1-row datasets", {
  skip_if_no_python()
  predictorMod <- importModule("Predictor")
  v1ModelDir <- file.path(roundTrips$ResNet$modelPath, "model")

  # Unavailable CUDA device index falls back to CPU with a warning
  pyQuote <- function(x) as.character(jsonlite::toJSON(x, auto_unbox = TRUE))
  res <- reticulate::py_run_string(sprintf("
import warnings
from Predictor import Predictor
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    pred = Predictor.load(%s, device='cuda:99')
device_str = str(pred.device)
warning_msgs = [str(w.message) for w in caught]
", pyQuote(v1ModelDir)))
  expect_equal(res$device_str, "cpu")
  expect_true(any(grepl("falling back to 'cpu'", res$warning_msgs, fixed = TRUE)))

  # Empty dataset and single-row dataset
  pred <- predictorMod$Predictor$load(v1ModelDir, device = "cpu")
  emptySubset <- torch$utils$data$Subset(simDataset, list())
  expect_length(as.numeric(pred$predict_proba(emptySubset)), 0)
  oneSubset <- torch$utils$data$Subset(simDataset, list(0L))
  oneProb <- as.numeric(pred$predict_proba(oneSubset))
  expect_length(oneProb, 1)
  expect_true(is.finite(oneProb) && oneProb >= 0 && oneProb <= 1)

  # Synthetic legacy 2.x checkpoints (standard, _orig_mod., and fine-tuned)
  legacyDir <- withr::local_tempdir()
  srcLegacy <- file.path(legacyDir, "source.pt")
  compiledLegacy <- file.path(legacyDir, "compiled.pt")
  ftLegacy <- file.path(legacyDir, "finetuned.pt")
  legacyCheck <- reticulate::py_run_string(sprintf("
import json, pathlib, sys, warnings
import torch
from Dataset import FeatureInfo
import Predictor

v1_dir = pathlib.Path(%s)
meta = json.loads((v1_dir / 'metadata.json').read_text(encoding='utf-8'))
sd = torch.load(v1_dir / 'weights.pt', map_location='cpu', weights_only=True)
model_params = dict(meta['model_kwargs'])
model_params['model_type'] = meta['model_class']
model_params['feature_info'] = FeatureInfo.from_dict(meta['feature_info'])

src_ckpt = {
    'model_state_dict': sd,
    'model_parameters': model_params,
    'estimator_settings': {'device': 'cpu', 'batch_size': 64},
    'epoch': 1,
}
torch.save(src_ckpt, %s)

compiled_ckpt = dict(src_ckpt)
compiled_ckpt['model_state_dict'] = {'_orig_mod.' + k: v for k, v in sd.items()}
torch.save(compiled_ckpt, %s)

ft_sd = dict(sd)
ft_sd['head.bias'] = ft_sd['head.bias'] + 0.5
ft_ckpt = {
    'model_state_dict': ft_sd,
    'model_parameters': {'model_path': %s, 'model_type': 'ResNet', 'feature_info': model_params['feature_info']},
    'estimator_settings': {'init_strategy': {'name': 'finetune'}, 'finetune_model_path': %s, 'device': 'cpu', 'batch_size': 64},
    'epoch': 1,
}
torch.save(ft_ckpt, %s)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    pred_base = Predictor.Predictor.load(%s, device='cpu')
legacy_warn_messages = [str(w.message) for w in caught]

with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    pred_comp = Predictor.Predictor.load(%s, device='cpu')
    pred_ft = Predictor.Predictor.load(%s, device='cpu')

# resolve_model_class() must not permanently add inst/python to sys.path
python_dir = str(pathlib.Path(Predictor.__file__).resolve().parent)
saved_path = list(sys.path)
sys.path[:] = [p for p in sys.path if p != python_dir]
try:
    Predictor.resolve_model_class('ResNet')
    sys_path_clean = python_dir not in sys.path
finally:
    sys.path[:] = saved_path
", pyQuote(v1ModelDir), pyQuote(srcLegacy), pyQuote(compiledLegacy),
   pyQuote(legacyDir), pyQuote(srcLegacy), pyQuote(ftLegacy),
   pyQuote(srcLegacy), pyQuote(compiledLegacy), pyQuote(ftLegacy)), local = TRUE)

  expect_true(any(grepl("weights_only=False", legacyCheck$legacy_warn_messages, fixed = TRUE)))
  expect_true(legacyCheck$sys_path_clean)

  pV1 <- as.numeric(pred$predict_proba(simDataset, verbose = FALSE))
  pBase <- as.numeric(legacyCheck$pred_base$predict_proba(simDataset, verbose = FALSE))
  pComp <- as.numeric(legacyCheck$pred_comp$predict_proba(simDataset, verbose = FALSE))
  pFt <- as.numeric(legacyCheck$pred_ft$predict_proba(simDataset, verbose = FALSE))
  expect_equal(pBase, pV1, tolerance = 1e-6)
  expect_equal(pComp, pBase, tolerance = 1e-6)
  expect_false(isTRUE(all.equal(pFt, pBase, tolerance = 1e-3)))

  # Legacy temporal checkpoint containing pickled PositionalEncodings object
  # must load even when inst/python is not on sys.path and PositionalEncodings
  # has not been imported yet.
  temporalLegacy <- file.path(legacyDir, "temporal_legacy.pt")
  temporalCheck <- reticulate::py_run_string(sprintf("
import pathlib, sys, warnings
import torch
from Dataset import FeatureInfo
import Predictor
from PositionalEncodings import SinusoidalPE

python_dir = str(pathlib.Path(Predictor.__file__).resolve().parent)
pe = SinusoidalPE(dim_token=8, max_time_id=16, dropout=0.0)
fi = FeatureInfo(vocabulary_size=20, numerical_feature_ids=[], max_time_id=16)
t_cls = Predictor.resolve_model_class('Transformer')
t_model = t_cls(
    feature_info=fi, num_blocks=1, dim_token=8, dim_out=1, num_heads=2,
    att_dropout=0.0, ffn_dropout=0.0, dim_hidden=16, pe_module=pe,
)
torch.save({
    'model_state_dict': t_model.state_dict(),
    'model_parameters': {
        'model_type': 'Transformer',
        'feature_info': fi,
        'num_blocks': 1, 'dim_token': 8, 'dim_out': 1, 'num_heads': 2,
        'att_dropout': 0.0, 'ffn_dropout': 0.0, 'dim_hidden': 16,
        'pe_module': pe,
    },
    'estimator_settings': {'device': 'cpu', 'batch_size': 16},
    'epoch': 1,
}, %s)

saved_path = list(sys.path)
saved_pe_mod = sys.modules.pop('PositionalEncodings', None)
sys.path[:] = [p for p in sys.path if p != python_dir]
try:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loaded_temporal = Predictor.Predictor.load(%s, device='cpu')
    sys_path_restored = python_dir not in sys.path
finally:
    sys.path[:] = saved_path
    if saved_pe_mod is not None:
        sys.modules['PositionalEncodings'] = saved_pe_mod
loaded_ok = isinstance(loaded_temporal.model, torch.nn.Module)
", pyQuote(temporalLegacy), pyQuote(temporalLegacy)), local = TRUE)

  expect_true(temporalCheck$loaded_ok)
  expect_true(temporalCheck$sys_path_restored)
})

test_that("all 12 positional encodings and RealMLP variants round-trip through v1 format", {
  skip_if_no_python()
  predictorMod <- importModule("Predictor")

  # All 12 positional encodings with temporal dataset
  tMapped <- PatientLevelPrediction::MapIds(
    simTemporal$trainData$Train$covariateData,
    cohort = simTemporal$trainData$Train$labels
  )
  tDataset <- createDataset(
    tMapped,
    labels = simTemporal$trainData$Train$labels,
    temporalSettings = list(maxSequenceLength = 16L, truncation = "tail", timeTokens = TRUE)
  )
  tSmall <- torch$utils$data$Subset(tDataset, as.list(0:7))
  tInfo <- tDataset$get_feature_info()

  peConfigs <- list(
    list(name = "NoPositionalEncoding"),
    list(name = "SinusoidalPE"),
    list(name = "LearnablePE"),
    list(name = "TapePE", base = 1000L),
    list(name = "RotaryPE"),
    list(name = "RelativePE"),
    list(name = "EfficientRPE"),
    list(name = "TemporalPE", learnable_sigma = TRUE),
    list(name = "StochasticConvPE"),
    list(name = "HybridRoPEConvPE"),
    list(name = "TUPE", base_pe_config = list(name = "SinusoidalPE", dropout = 0.0)),
    list(name = "ALiBiPE")
  )
  for (pe in peConfigs) {
    settings <- setTransformer(
      numBlocks = 1, dimToken = 8, dimOut = 1, numHeads = 2,
      attDropout = 0, ffnDropout = 0, dimHidden = 16, temporal = TRUE,
      temporalSettings = list(
        maxSequenceLength = 16, truncation = "tail", timeTokens = TRUE,
        positionalEncoding = pe
      ),
      estimatorSettings = quickEstimator()
    )
    est <- estimatorFor(settings, tInfo)
    saveDir <- withr::local_tempdir()
    est$save(saveDir)
    loaded <- predictorMod$Predictor$load(saveDir, device = "cpu")
    expect_equal(
      as.numeric(loaded$predict_proba(tSmall)),
      as.numeric(est$predict_proba(tSmall)),
      tolerance = 1e-6,
      label = pe$name
    )
  }

  # RealMLP non-paper mode + numeric embedding modes + vector feature scaling
  realMlpVariants <- list(
    list(paperMode = FALSE, tokenAggregation = "mean", featureScaleMode = "scalar", numericEmbeddingMode = "scale"),
    list(paperMode = FALSE, tokenAggregation = "sum_len_norm", featureScaleMode = "vector", numericEmbeddingMode = "pl"),
    list(paperMode = TRUE, tokenAggregation = "sum", featureScaleMode = "vector", numericEmbeddingMode = "pbld")
  )
  smallSub <- torch$utils$data$Subset(simDataset, as.list(0:7))
  info <- simDataset$get_feature_info()
  realMlpEst <- setEstimator(
    learningRate = 1e-3, batchSize = 64, epochs = 1, seed = 42,
    device = "cpu", scheduler = NULL
  )
  for (v in realMlpVariants) {
    settings <- setRealMLP(
      numLayers = 1, sizeHidden = 8, dropout = 0, sizeEmbedding = 8,
      paperMode = v$paperMode,
      tokenAggregation = v$tokenAggregation,
      featureScaleMode = v$featureScaleMode,
      numericEmbeddingMode = v$numericEmbeddingMode,
      estimatorSettings = realMlpEst
    )
    est <- estimatorFor(settings, info)
    saveDir <- withr::local_tempdir()
    est$save(saveDir)
    loaded <- predictorMod$Predictor$load(saveDir, device = "cpu")
    expect_equal(
      as.numeric(loaded$predict_proba(smallSub)),
      as.numeric(est$predict_proba(smallSub)),
      tolerance = 1e-6,
      label = paste(v$paperMode, v$numericEmbeddingMode, v$featureScaleMode)
    )
  }
})
