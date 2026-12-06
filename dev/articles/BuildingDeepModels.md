# Building Deep Learning Models

## Introduction

### DeepPatientLevelPrediction

Patient level prediction aims to use historic data to learn a function
between an input (a patient’s features such as age/gender/comorbidities
at index) and an output (whether the patient experienced an outcome
during some time-at-risk). Deep learning is an example of the current
state-of-the-art classifiers that can be implemented to learn the
function between inputs and outputs.

Deep Learning models are widely used to automatically learn high-level
feature representations from the data, and have achieved remarkable
results in image processing, speech recognition and computational
biology. Recently, interesting results have been shown using large
observational healthcare data (e.g., electronic healthcare data or
claims data), but more extensive research is needed to assess the power
of Deep Learning in this domain.

This vignette describes how you can use the Observational Health Data
Sciences and Informatics (OHDSI)
[`PatientLevelPrediction`](https://github.com/OHDSI/PatientLevelPrediction)
package and
[`DeepPatientLevelPrediction`](https://github.com/OHDSI/DeepPatientLevelPrediction)
package to build Deep Learning models. This vignette assumes you have
read and are comfortable with building patient level prediction models
as described in the [`BuildingPredictiveModels`
vignette](https://ohdsi.github.io/PatientLevelPrediction/articles/BuildingPredictiveModels.html).
Furthermore, this vignette assumes you are familiar with Deep Learning
methods.

### Background

Deep Learning models are built by stacking an often large number of
neural network layers that perform feature engineering steps, e.g.,
embedding, and are collapsed in a final linear layer (equivalent to
logistic regression). These algorithms need a lot of data to converge to
a good representation, but currently the sizes of the large
observational healthcare databases are growing fast which would make
Deep Learning an interesting approach to test within OHDSI’s
[Patient-Level Prediction
Framework](https://ohdsi.github.io/PatientLevelPrediction/). The current
implementation allows us to perform research at scale on the value and
limitations of Deep Learning using observational healthcare data.

In the package we use PyTorch through the `reticulate` package.

Many network architectures have recently been proposed and we have
implemented a number of them, however, this list will grow in the near
future. It is important to understand that some of these architectures
require a 2D data matrix, i.e. \|patient\|x\|feature\|, and others use a
3D data matrix \|patient\|x\|feature\|x\|time\|. The [FeatureExtraction
package](https://github.com/OHDSI/FeatureExtraction) has been extended
to enable the extraction of both data formats as will be described with
examples below.

Note that training Deep Learning models is computationally intensive,
our implementation therefore supports both GPU and CPU. A GPU is highly
recommended for most deep learning model development.

### Requirements

Full details about the package requirements and instructions on
installing the package can be found in
[`vignette("Installing")`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/articles/Installing.md).

### Integration with PatientLevelPrediction

The `DeepPatientLevelPrediction` package provides additional model
settings that can be used within the `PatientLevelPrediction` package
`runPlp()` and `runMultiplePlp()` functions. To use both packages you
first need to pick the deep learning architecture you wish to fit (see
below) and then you specify this as the modelSettings inside `runPlp()`.

The model examples below assume you have already loaded both packages
and created `plpData` and `populationSettings` as shown in the
first-model vignette.

``` r

library(DeepPatientLevelPrediction)

# Pick the model settings from DeepPatientLevelPrediction.
deepLearningModel <- DeepPatientLevelPrediction::setResNet()
```

``` r

# load the data
plpData <- PatientLevelPrediction::loadPlpData('locationOfData')

# use PatientLevelPrediction to fit model
deepLearningResult <- PatientLevelPrediction::runPlp(
    plpData = plpData,
    outcomeId = 1230,
    modelSettings = deepLearningModel,
    analysisId = 'resNetTorch',
    populationSettings = populationSettings,
    saveDirectory = file.path(tempdir(), 'resNetTorch'),
    ...
  )
```

## Non-Temporal Architectures

We implemented the following non-temporal (2D data matrix)
architectures:

### Simple MultiLayerPerceptron

#### Overall concept

A multilayer perceptron (MLP) model is a directed graph consisting of an
input layer, one or more hidden layers and an output layer. The model
takes in the input feature values and feeds these forward through the
graph to determine the output class. A process known as
‘backpropagation’ is used to train the model. Backpropagation requires
some ground truth and involves automatically calculating the derivative
of the model parameters with respect to the error between the model’s
predictions and ground truth. Then the model learns how to adjust the
model’s parameters to reduce the error.

#### Example

##### Set Function

To use the package to fit an MLP model you can use the
[`setMultiLayerPerceptron()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setMultiLayerPerceptron.md)
function to specify the hyperparameter settings for the MLP.

##### Inputs

The `numLayers` and `sizeHidden` inputs define the network topology via
the number of layers and neurons in the network’s hidden layers.

The `dropout` input specifies the probability that a layer randomly sets
some inputs to 0 at each step during training time. A value of `0.2`
means that 20% of the layer’s inputs will be set to 0. This is used to
reduce overfitting.

The `sizeEmbedding` input specifies the size of the embedding used. The
first layer is an embedding layer which converts each sparse feature to
a dense learned vector. An embedding is a lower dimensional projection
of the features where distance between points is a measure of
similarity.

The `weightDecay` input corresponds to the weight decay in the objective
function. During model fitting the aim is to minimize the objective
function. The objective function is made up of the prediction error (the
difference between the prediction vs the truth) plus the square of the
weights multiplied by the weight decay. The larger the weight decay, the
more you penalize having large weights. If you set the weight decay too
large, the model will never fit well enough, if you set it too low, you
need to be careful of overfitting (so try to stop model fitting
earlier).

The `learningRate` input is the learning rate which is a hyperparameter
that controls how much to change the model in response to the estimated
error each time the model weights are updated. The smaller the
`learningRate` the longer it will take to fit the model and the model
weights may get stuck, but if the `learningRate` is too large, the
weights may sub-optimally converge too fast.

The `seed` lets the user use the same random initialization of the
network’s weights as a previous run.

Each model’s settings function defaults to one set of hyperparameters,
so it trains one model. To search hyperparameters, give several values
for the hyperparameters you want to tune; the examples in each
function’s help page show the search space the package used to search by
default.

`PatientLevelPrediction` runs the search, as the
`hyperparameterSettings` of `runPlp()` say. By default, from
[`PatientLevelPrediction::createHyperparameterSettings()`](https://ohdsi.github.io/PatientLevelPrediction/reference/createHyperparameterSettings.html),
it is a grid search: it fits every combination of the values. Since
neural networks can be very flexible and have many hyperparameter
combinations it’s almost never feasible to do a full grid search unless
the network is really small. A random search,
`createHyperparameterSettings(search = "random", sampleSize = 10)`, fits
a sample of the combinations. Each candidate is scored by
cross-validation on the training data, and the best one is fitted on all
the training data.

Each fit holds out part of its training data, 10% by default
(`holdoutFraction` in
[`setEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setEstimator.md)),
to choose the best epoch and to stop early.

The `device` specifies what device to use. Either `cpu` or `cuda`. If
you have multiple GPUs, use `cuda:x`, where `x` is the GPU number as
seen in `nvidia-smi`.

The `batchSize` corresponds to the number of data points (patients) used
per iteration to estimate the network error during model fitting.

The `epochs` corresponds to how many times to run through the entire
training data while fitting the model.

##### Example Code

For example, the following code will try 10 different network
configurations sampled from the possible combinations given and pick the
one that obtains the greatest AUROC via cross validation in the training
data and then fit the model with that configuration using all the
training data. The standard output of `runPlp()` will be returned - this
contains the MLP model along with the performance details and settings.
Note that all possible combinations are 2*2*2\*2 or 16 but
`sampleSize = 10` tries only 10 of those.

``` r

modelSettings <- setMultiLayerPerceptron(
  numLayers = c(3L, 5L),
  sizeHidden = c(64L, 128L),
  dropout = c(0.2),
  sizeEmbedding = c(32L, 64L),
  estimatorSettings = setEstimator(
    learningRate = c(1e-3, 1e-4),
    weightDecay = c(1e-5),
    batchSize = c(128L),
    epochs=c(5L),
    seed=12L
  )
)
```

``` r

mlpResult <- PatientLevelPrediction::runPlp(
    plpData = plpData,
    outcomeId = 3,
    modelSettings = modelSettings,
    hyperparameterSettings = PatientLevelPrediction::createHyperparameterSettings(
      search = "random", sampleSize = 10, randomSeed = 42
    ),
    analysisId = 'MLP',
    analysisName = 'Testing Deep Learning',
    populationSettings = populationSettings,
    splitSettings = PatientLevelPrediction::createDefaultSplitSetting(),
    preprocessSettings = PatientLevelPrediction::createPreprocessSettings(),
    executeSettings = PatientLevelPrediction::createExecuteSettings(
      runSplitData = TRUE,
      runSampleData = FALSE,
      runFeatureEngineering = FALSE,
      runPreprocessData = TRUE,
      runModelDevelopment = TRUE,
      runCovariateSummary = FALSE
    ),
    saveDirectory = file.path(tempdir(), 'MLP')
  )
```

### ResNet

#### Overall concept

Deep learning models are often trained via a process known as gradient
descent. During this process the network weights are updated based on
the gradient of the error function for the current weights. However, as
the number of layers in the network increases, there is a greater chance
of experiencing an issue known as vanishing or exploding gradients. The
vanishing or exploding gradient is when the gradient goes to 0 or
infinity, which negatively impacts the model fitting.

The residual network (ResNet) was introduced to address the vanishing or
exploding gradient issue. It works by adding connections between
non-adjacent layers, termed a ‘skip connection’.

The ResNet calculates embeddings for every feature and then averages
them to compute an embedding per patient.

Our implementation of a ResNet for tabular data is based on [this
paper](https://arxiv.org/abs/2106.11959).

#### Example

##### Set Function

To use the package to fit a ResNet model you can use the
[`setResNet()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setResNet.md)
function to specify the hyperparameter settings for the network.

##### Inputs

###### Model inputs:

`numLayers`: How many layers to use in the model.

`sizeHidden`: How many neurons in each hidden layer

`hiddenFactor`: How much to increase number of neurons in each layer
(see paper)

`residualDropout` and `hiddenDropout`: How much dropout to apply in
hidden layer or residual connection

`sizeEmbedding` : The size of the initial embedding layer

###### Estimator inputs:

`weightDecay` : How much weight decay to apply, which penalizes bigger
weights

`learningRate` : Which learning rate to use

`seed` : seed for weight initialization

`device` : Which device to use, such as a `cpu` or a `gpu`

`batchSize` : Size of batch of data used per iteration during training

`epochs` : How many runs through the data

###### Hyperparameter tuning:

The search over the values given is set with the
`hyperparameterSettings` of `runPlp()`, as for the MLP above.

##### Example Code

For example, the following code will fit a two layer ResNet where each
layer has 32 neurons which increases by a factor of two before
decreasing again (hiddenFactor). 10% of inputs to each layer and
residual connection within the layer are randomly zeroed during training
but not testing. The embedding layer has 32 neurons. Learning rate of
3e-4 with weight decay of 1e-6 is used for the optimizer. No
hyperparameter search is done since each input only includes one option.

``` r

resnetSettings <- setResNet(
  numLayers = c(2L),
  sizeHidden = c(32L),
  hiddenFactor = c(2L),
  residualDropout = c(0.1),
  hiddenDropout = c(0.1),
  sizeEmbedding = c(32L),
  estimatorSettings = setEstimator(learningRate = c(3e-4),
                                   weightDecay = c(1e-6),
                                   #device='cuda:0', # uncomment to use GPU
                                   batchSize = 128L,
                                   epochs = 3L,
                                   seed = 42L)
)
```

``` r

resResult <- PatientLevelPrediction::runPlp(
    plpData = plpData,
    outcomeId = 3,
    modelSettings = resnetSettings,
    analysisId = 'ResNet',
    analysisName = 'Testing ResNet',
    populationSettings = populationSettings,
    splitSettings = PatientLevelPrediction::createDefaultSplitSetting(),
    preprocessSettings = PatientLevelPrediction::createPreprocessSettings(),
    executeSettings = PatientLevelPrediction::createExecuteSettings(
      runSplitData = TRUE,
      runSampleData = FALSE,
      runFeatureEngineering = FALSE,
      runPreprocessData = TRUE,
      runModelDevelopment = TRUE,
      runCovariateSummary = FALSE
    ),
    saveDirectory = file.path(tempdir(), 'ResNet')
  )
```

### RealMLP

#### Overall concept

RealMLP is a tabular neural network with paper-aligned defaults for
optimizer settings, schedules, feature scaling, and data-dependent
initialization. It is exposed through
[`setRealMLP()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setRealMLP.md)
and can be used as the `modelSettings` argument in
[`PatientLevelPrediction::runPlp()`](https://ohdsi.github.io/PatientLevelPrediction/reference/runPlp.html).

Like the other model setting helpers,
[`setRealMLP()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setRealMLP.md)
can be called with one value per argument for a fixed model
configuration, or with multiple values for tunable parameters such as
`numLayers`, `sizeHidden`, `dropout`, and `sizeEmbedding` to run a
hyperparameter or sensitivity search. `PatientLevelPrediction` runs a
grid search over the supplied values by default;
`hyperparameterSettings = PatientLevelPrediction::createHyperparameterSettings(search = "random", sampleSize = )`
in `runPlp()` samples from them instead.

Its `estimatorSettings` default to the training settings of the paper:
AdamW with a learning rate of 2e-3 and weight decay of 0.02, batches of
256 and 256 epochs, keeping the epoch with the lowest validation loss.
Pass your own
[`setEstimator()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setEstimator.md)
to change them, for example to train on a GPU or with fewer epochs.
RealMLP follows its own learning rate schedule, so a `scheduler` is
ignored.

#### Example Code

``` r

modelSettings <- setRealMLP(
  numLayers = 3L,
  sizeHidden = 256L,
  dropout = 0.15
)

# the paper's training settings on a GPU, with 100 epochs
modelSettings <- setRealMLP(
  numLayers = 3L,
  sizeHidden = 256L,
  dropout = 0.15,
  estimatorSettings = setEstimator(
    learningRate = 2e-3,
    weightDecay = 0.02,
    batchSize = 256L,
    epochs = 100L,
    device = "cuda",
    scheduler = NULL,
    earlyStopping = NULL,
    metric = "loss"
  )
)
```

``` r

realMlpResult <- PatientLevelPrediction::runPlp(
    plpData = plpData,
    outcomeId = 3,
    modelSettings = modelSettings,
    analysisId = 'RealMLP',
    analysisName = 'Testing RealMLP',
    populationSettings = populationSettings,
    splitSettings = PatientLevelPrediction::createDefaultSplitSetting(),
    preprocessSettings = PatientLevelPrediction::createPreprocessSettings(),
    executeSettings = PatientLevelPrediction::createExecuteSettings(
      runSplitData = TRUE,
      runSampleData = FALSE,
      runFeatureEngineering = FALSE,
      runPreprocessData = TRUE,
      runModelDevelopment = TRUE,
      runCovariateSummary = FALSE
    ),
    saveDirectory = file.path(tempdir(), 'RealMLP')
  )
```

For example, the following settings define 16 RealMLP configurations, of
which `createHyperparameterSettings(search = "random", sampleSize = 4)`
in `runPlp()` fits four:

``` r

modelSettings <- setRealMLP(
  numLayers = c(2L, 3L),
  sizeHidden = c(128L, 256L),
  dropout = c(0.1, 0.2),
  numericEmbeddingMode = c("scale", "pbld")
)
```

### Transformer

#### Overall concept

Recently there has been a surge of models in natural language processing
and computer vision that utilize attention. This is a technique where
the model learns where to look and what to focus on in the input data.
This was first described in the attention is all you need
[paper](https://arxiv.org/abs/1706.03762). Here we have used an
implementation that has shown good performance on non-temporal tabular
data from this [paper](https://arxiv.org/abs/2106.11959).

This architecture is computationally expensive and scales badly with
longer sequence length. In this case the sequence is the amount of
features each patient has. Users need to be aware of how many features
they are feeding to the model since this will affect the computation
time heavily. This is something you control in `FeatureExtraction` when
you create your `covariateSettings`.

This section describes the non-temporal transformer. For transformer
models using temporal sequence covariates, see the temporal transformer
vignette.

#### Examples

##### Set Function

To use the package to fit a Transformer model you can use the
[`setTransformer()`](https://ohdsi.github.com/DeepPatientLevelPrediction/dev/reference/setTransformer.md)
function to specify the hyperparameter settings for the network.

##### Inputs

The training and hyperparameter tuning inputs are the same as for the
ResNet.

###### Model inputs:

`numBlocks` : How many Transformer blocks to use, each block includes a
self-attention layer and a feedforward block with two linear layers.

`dimToken` : Dimension of the embedding for each feature.

`dimOut` : Dimension of output, for binary problems this is 1.

`numHeads` : Number of attention heads for the self-attention,
`dimToken` needs to be divisible by `numHeads`.

`attDropout`, `ffnDropout` : How much dropout to apply on attentions or
feedforward block

`dimHidden` : How many neurons in linear layers inside the feedforward
block

##### Example Code

``` r

modelSettings <- setTransformer(numBlocks = 3L,
                                dimToken = 32L,
                                dimOut = 1,
                                numHeads = 4L,
                                attDropout = 0.25,
                                ffnDropout = 0.25,
                                dimHidden = 128L,
                                estimatorSettings = setEstimator(
                                  learningRate = 3e-4,
                                  weightDecay = 1e-6,
                                  batchSize = 128L,
                                  epochs = 10L,
                                  device = 'cpu'
                                ))
```

``` r

TransformerResult <- PatientLevelPrediction::runPlp(
    plpData = plpData,
    outcomeId = 3,
    modelSettings = modelSettings,
    analysisId = 'Transformer',
    analysisName = 'Testing transformer',
    populationSettings = populationSettings,
    splitSettings = PatientLevelPrediction::createDefaultSplitSetting(),
    preprocessSettings = PatientLevelPrediction::createPreprocessSettings(),
    executeSettings = PatientLevelPrediction::createExecuteSettings(
      runSplitData = TRUE,
      runSampleData = FALSE,
      runFeatureEngineering = FALSE,
      runPreprocessData = TRUE,
      runModelDevelopment = TRUE,
      runCovariateSummary = FALSE
    ),
    saveDirectory = file.path(tempdir(), 'Transformer')
  )
```

## Acknowledgments

Considerable work has been dedicated to providing the
`DeepPatientLevelPrediction` package.

``` r

citation("DeepPatientLevelPrediction")
```

    ## To cite package 'DeepPatientLevelPrediction' in publications use:
    ## 
    ##   Fridgeirsson E, Reps J, Chan You S, Kim C, John H (2026).
    ##   _DeepPatientLevelPrediction: Deep Learning for Patient-Level
    ##   Prediction_. R package version 2.4.0.9999,
    ##   <https://ohdsi.github.io/DeepPatientLevelPrediction/>.
    ## 
    ## A BibTeX entry for LaTeX users is
    ## 
    ##   @Manual{,
    ##     title = {DeepPatientLevelPrediction: Deep Learning for Patient-Level Prediction},
    ##     author = {Egill Fridgeirsson and Jenna Reps and Seng {Chan You} and Chungsoo Kim and Henrik John},
    ##     year = {2026},
    ##     note = {R package version 2.4.0.9999},
    ##     url = {https://ohdsi.github.io/DeepPatientLevelPrediction/},
    ##   }

**Please reference this paper if you use the PLP Package in your work:**

Reps JM, Schuemie MJ, Suchard MA, Ryan PB, Rijnbeek PR. Design and
implementation of a standardized framework to generate and evaluate
patient-level prediction models using observational healthcare data. J
Am Med Inform Assoc. 2018;25(8):969-975. <doi:10.1093/jamia/ocy032>.
