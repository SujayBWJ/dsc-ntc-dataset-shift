# Network Traffic Classification under Dataset Shift: Project Report

## Document purpose

This report describes the implemented project, methodology, code, experiments,
results, limitations, dashboard, and reproducibility plan. It is written as a
submission/report draft and should be checked against the current repository
and presentation requirements before final submission.

The report distinguishes:

1. within-dataset performance;
2. cross-dataset transfer performance;
3. binary application-classification experiments;
4. reconstructed Unicauca experiments;
5. paper claims that were not exactly reproduced.

## 1. Abstract

Network traffic classification can be affected substantially by changes in
data source, capture environment, feature distributions, and application
labels. This project implements and compares deep-learning and classical
machine-learning approaches for traffic classification, with emphasis on
lightweight depthwise-separable convolution, dataset shift, model
interpretability, confidence, and user-facing presentation.

The repository compares a DSC-CNN and a conventional CNN-like baseline and
adds XGBoost as a classical third model for packet-level transfer experiments.
It uses UTMobileNet2021 and 5G packet captures for bidirectional Netflix versus
YouTube-style binary transfer experiments, and separate local scripts/processes
for Unicauca analyses.

The results should not be presented as one universal accuracy for every dataset,
model, or task. Neural within-dataset and cross-dataset results differ
substantially; XGBoost results differ in the reverse transfer direction; and
Unicauca tasks have separate scopes. The report therefore separates
within-dataset, cross-dataset, and focused binary tasks and records limitations.

## 2. Problem statement

The central problem is:

> Can lightweight models classify network traffic reliably, and how robust are
> those models when tested on data from a different dataset/domain?

Traditional accuracy measured only on a held-out portion of the source dataset
does not answer the transfer question. If source and target datasets have
different captures, distributions, label conventions, or feature domains, a
model can perform well in-domain and fail cross-domain.

The project therefore measures:

- within-dataset/source holdout performance;
- bidirectional cross-dataset transfer;
- model size and approximate computational cost;
- uncertainty/confidence behavior;
- explainability through SHAP;
- whether a classical XGBoost model behaves differently from neural baselines.

## 3. Objectives

The objectives are:

1. implement a lightweight DSC-CNN;
2. implement a conventional convolutional baseline;
3. evaluate both using consistent preprocessing and source/target labels;
4. evaluate bidirectional dataset transfer;
5. add XGBoost as a classical third model;
6. evaluate Unicauca in clearly identified task scopes;
7. calculate accuracy and complementary metrics;
8. examine confidence/calibration;
9. provide SHAP-based explanations;
10. create a dashboard that explains results to non-specialist users;
11. document limitations and avoid unsupported claims.

## 4. Scope

### 4.1 Packet datasets

The main transfer implementation uses:

- UTMobileNet2021;
- 5G traffic datasets.

The packet experiments use Netflix and YouTube as the common two-class scope.
The repository maps dataset-specific labels to `netflix` and `youtube`.

Two directional tasks are evaluated:

- UTMobileNet2021 → 5G;
- 5G → UTMobileNet2021.

“Within-dataset” refers to a holdout from the source dataset. “Target” refers
to the full or evaluated target dataset after source training.

### 4.2 Unicauca

Unicauca is used in separate repository experiments:

- a reconstructed many-class task;
- a focused two-application binary task;
- paper-style/15-class attempts in other scripts.

The Unicauca binary task is not interchangeable with:

- the reconstructed many-class task;
- an exact paper preprocessing pipeline;
- UTMobileNet2021/5G tasks.

The exact prepared dataset/notebook from an external paper may not be present;
therefore, exact paper reproduction should not be claimed solely from a
paper-like local reconstruction.

## 5. Repository overview

| File/directory | Purpose |
|---|---|
| `app.py` | Streamlit dashboard |
| `models/lightweight_dsc.py` | DSC-CNN |
| `models/baseline_cnn.py` | conventional CNN baseline |
| `utils/preprocess.py` | traffic dataset loading/preprocessing |
| `train_and_eval.py` | shared neural training/evaluation |
| `cross_dataset_runs.py` | DSC/baseline cross-dataset experiment |
| `cross_dataset_xgb.py` | XGBoost cross-dataset experiment |
| `unicauca_reproduction.py` | Unicauca reconstructed neural experiment |
| `unicauca_binary_improve.py` | focused Unicauca binary XGBoost experiment |
| `run_all.py` | bounded pipeline orchestration |
| `config.yaml` | machine-specific dataset paths/settings |
| `experiment_config.json` | source/target experiment specification |
| `tests/` | unit tests |
| `PROJECT_GUIDE.md` | detailed code/operation guide |
| `PROJECT_REPORT.md` | this submission/report draft |
| `results-final-v2/` | saved JSON, checkpoints, reports, and explainability |

## 6. Data sources and label handling

### 6.1 UTMobileNet2021

The UTMobileNet2021 loader uses filename/application conventions. Rows belonging
to mapped Netflix/YouTube labels are selected. The exact `_load_dataset()` call
is in `cross_dataset_runs.py`.

### 6.2 5G traffic

The 5G loader uses parent-directory labels. Configured values include:

- `Netflix`;
- `YouTube`;
- `YouTube_Live`, mapped to YouTube.

Repository analysis records that all evaluated 5G Netflix samples came from one
capture file. This is a serious limitation and could allow capture identity,
network environment, or file-level patterns to act as shortcuts.

### 6.3 Unicauca

The local Unicauca CSV is read in chunks for the reconstructed run. Binary
Unicauca scripts filter the selected two application labels and balance rows.

The local binary experiment exports a model, transformer, test samples,
feature names, and metrics. The 97.45% binary result must be identified with
the exact local task/split and must not be generalized.

## 7. Preprocessing

`utils/preprocess.py` performs or supports:

- CSV/TSV/ZIP discovery;
- delimiter detection;
- label-source handling;
- label-map application;
- row caps;
- canonical packet feature derivation;
- common source/target feature selection;
- numeric/categorical transformers.

### 7.1 Numeric preprocessing

Numeric columns use median imputation and standardization. Median imputation
fills missing numeric values using the training data's median. Standardization
removes the scale dependence of features.

### 7.2 Categorical preprocessing

Categorical columns use constant missing-value imputation and one-hot encoding.
Unknown target categories can be handled without silently fitting on target
data.

### 7.3 Source-fitted transformation

The source transformer is fitted on source training data and applied to:

- source test data;
- target data.

This prevents target test data from influencing preprocessing fit.

If target-only categories appear, the repository's unknown-category handling
depends on the exact transformer configuration.

## 8. DSC-CNN architecture

The DSC-CNN is implemented in `models/lightweight_dsc.py`.

### 8.1 Depthwise separable convolution

A standard convolution combines spatial/channel filtering in one operation.
A depthwise separable convolution separates this into:

1. depthwise convolution;
2. pointwise 1x1 convolution.

The depthwise stage filters channels independently. The pointwise stage
combines channels.

Potential benefits:

- fewer parameters;
- fewer operations;
- smaller model footprint.

Actual parameter and FLOP values must come from the implementation and
saved efficiency report, not an external architectural description.

### 8.2 GroupNorm

GroupNorm normalizes groups of channels. It is independent of batch size,
which can matter for small or variable batches.

### 8.3 ReLU

ReLU introduces a non-linear activation and can help the network represent
complex functions.

### 8.4 Architecture flow

The 1-D DSC implementation includes:

- 1-D DSC blocks;
- Inception-style branches;
- concatenated/mixed features;
- GroupNorm;
- ReLU;
- pooling;
- dropout;
- final classifier.

Exact channel counts and kernels should be cited from
`models/lightweight_dsc.py`.

## 9. Standard CNN baseline

`models/baseline_cnn.py` implements conventional 1-D convolutions. It is meant
to provide a standard-convolution comparison to DSC-CNN.

For a fair comparison, source data, labels, split, epochs, and preprocessing
should be documented consistently. Parameter count and FLOP count are
architecture-dependent and must be interpreted with the same measurement
method.

## 10. Neural training

Shared neural training is implemented in `train_and_eval.py`.

### 10.1 DataLoader

Training rows become a `TensorDataset`; `DataLoader` creates batches and can
shuffle them.

### 10.2 Loss

Cross entropy compares model logits/predicted class scores with integer labels.
Class weights can compensate for class-frequency imbalance.

### 10.3 Optimizer

The shared runner uses Adam with a repository-defined learning rate.

### 10.4 Training loop

For each epoch:

1. set model to training mode;
2. retrieve a batch;
3. move data to the selected device;
4. clear gradients;
5. perform forward pass;
6. calculate loss;
7. backpropagate;
8. update parameters.

### 10.5 Prediction

The model produces logits. Softmax converts logits to probabilities for
confidence reporting. Argmax selects the predicted class.

## 11. Cross-dataset experiment

`cross_dataset_runs.py` performs bidirectional packet experiments.

For each seed:

1. select source and target datasets;
2. select shared labels;
3. identify common features;
4. split source rows into train/test;
5. fit preprocessing on source train data;
6. transform source test and target data;
7. train DSC/baseline;
8. evaluate source test holdout;
9. evaluate target dataset;
10. save checkpoint/sample/transformer.

The same source test target is not necessarily identical to target transfer
accuracy. The report must name each metric.

## 12. XGBoost experiment

`cross_dataset_xgb.py` implements the third classical model.

The experiment uses:

- binary logistic objective;
- 300 estimators;
- maximum depth 6;
- learning rate 0.08;
- subsampling;
- column subsampling;
- histogram tree method;
- fixed seeds;
- source-fitted preprocessing.

For each pair and seed:

1. split source;
2. fit source transformer;
3. train XGBoost;
4. predict source test rows;
5. predict target rows;
6. calculate metrics;
7. save model, transformer, test samples, and feature names.

XGBoost returns probabilities via `predict_proba()`. Neural parameters and FLOPs
cannot be compared directly with XGBoost tree structure. Training/inference
time is reported where available.

## 13. Accuracy and complementary metrics

### 13.1 Accuracy

Accuracy is:

\[
\text{Accuracy} = \frac{\text{number of correct predictions}}
{\text{total predictions}}
\]

In `train_and_eval.py`, `_evaluate()` calls scikit-learn
`accuracy_score(labels, predictions)`.

### 13.2 Balanced accuracy

Balanced accuracy gives per-class recall equal weighting. It can be more
informative when classes are imbalanced.

### 13.3 Macro precision/recall/F1

Macro metrics calculate a metric for each class and then average classes
equally:

\[
\text{Macro F1} = \frac{1}{C}\sum_{c=1}^{C} F1_c
\]

The implementation uses `precision_recall_fscore_support(..., average="macro",
zero_division=0)`.

### 13.4 Confusion matrix

A confusion matrix's:

- rows represent true classes;
- columns represent predicted classes;
- diagonal entries represent correct predictions;
- off-diagonal entries represent errors.

For binary classification, it can expose whether one class is systematically
misclassified as the other.

### 13.5 Selected-class fraction

When Netflix/YouTube or another binary mapping is used, the predicted
reference-class fraction is the fraction of predictions assigned to that
reference class.

It is not accuracy. It can reveal severe class-collapse behavior even when
accuracy is near chance.

## 14. Confidence and calibration

### 14.1 Neural confidence

Neural logits are passed through softmax. The maximum probability is used as
confidence. It should not be described as guaranteed probability.

### 14.2 XGBoost confidence

XGBoost `predict_proba()` returns class probabilities. Maximum probability is
used as confidence in compatible dashboard views.

### 14.3 Mean confidence

Mean confidence is the average maximum probability over the evaluated sample.

### 14.4 Confidence minus accuracy

This is:

\[
\text{confidence - accuracy}
= \text{mean confidence} - \text{observed accuracy}
\]

Positive values can indicate overconfidence on average; negative values can
indicate underconfidence.

### 14.5 ECE

Expected Calibration Error:

1. predictions are grouped into confidence bins;
2. mean confidence is calculated per bin;
3. observed correctness is calculated per bin;
4. absolute gap is weighted by bin population.

Lower ECE generally means better calibration. Calibration should be evaluated
on a separate set in a production deployment.

## 15. Unicauca experiments

### 15.1 Reconstructed neural experiment

`unicauca_reproduction.py`:

- reads the local CSV in chunks;
- applies bounded/reservoir sampling;
- removes identifier/time/target-adjacent columns according to the script;
- creates feature transformations;
- uses group-aware split logic;
- trains DSC/baseline;
- writes per-seed and summary metrics.

The exact result and task should be named. Do not describe a 141-class
reconstruction as exact paper reproduction.

### 15.2 Focused binary XGBoost experiment

`unicauca_binary_improve.py`:

- reads the local Unicauca CSV;
- filters the two selected classes;
- balances rows;
- removes/filters features;
- uses a flow-key-aware split;
- trains XGBoost;
- exports model/checkpoint, transformer, samples, feature names, and metrics.

The saved binary test accuracy is approximately 97.45%. It is a focused binary
result and must not be used as an accuracy for all Unicauca classes.

## 16. SHAP

The neural SHAP view evaluates selected input rows and feature contributions.
The XGBoost view uses a `TreeExplainer`.

SHAP does not prove causation. Correlated features can share attribution.
Absolute SHAP magnitude can indicate influence for a selected prediction/output,
not necessarily real-world causal importance.

## 17. Dashboard

`app.py` is built with Streamlit.

The interface has six tabs:

### 17.1 Overview

Explains the current task and directs the user through the dashboard.

### 17.2 Results

Shows saved metrics and confidence/calibration values.

### 17.3 Try a sample

Allows selection of a saved test row and displays:

- prediction;
- true label;
- confidence;
- correct/incorrect status.

For XGBoost, the app loads saved seed-0 models/samples where available.

### 17.4 Explain prediction

Shows SHAP or TreeSHAP for selected saved rows.

### 17.5 Research findings

Displays within-dataset/cross-dataset comparisons and XGBoost rows.

### 17.6 Glossary

Explains technical and network terms.

The dashboard loads saved artifacts; it does not generally retrain models when
the page is opened.

## 18. Results summary

Exact values can change with reruns and environment. The repository's saved
cross-dataset XGBoost and neural packet summaries should be the source for final
presentation numbers.

Representative packet summaries in repository artifacts include:

- UTMobileNet2021 → 5G DSC-CNN target/cross-dataset accuracy around 95.96%;
- UTMobileNet2021 → 5G XGBoost target/cross-dataset accuracy around 95.645%;
- 5G → UTMobileNet2021 XGBoost target accuracy around 50%;
- source 5G within-dataset XGBoost around 100%.

The reverse 50% XGBoost result can be explained by severe transfer failure and
target class-collapse/all-one-class behavior; it should not be described as a
good model simply because 50% is above random in binary terms. If the model
predicts one class, inspect predicted Netflix fraction/confusion matrix.

For Unicauca focused binary XGBoost, the saved test accuracy is approximately
97.45%.

These values are not interchangeable. A report table must label:

- dataset/task;
- source;
- target;
- model;
- within/target metric;
- seed summary;
- limitations.

## 19. Known limitations

### 19.1 Capture leakage

Repository analysis says all 5G Netflix samples in the evaluated captures came
from one capture file. A model may learn capture identity instead of general
traffic application behavior.

### 19.2 Cross-dataset shift

Source/target feature distributions and captures can differ. Target accuracy
can collapse even if source holdout accuracy is high.

### 19.3 Task mismatch

Binary packet tasks, many-class Unicauca, and paper-style 15-class tasks are
different. Combining their accuracies is misleading.

### 19.4 Paper reproduction

An exact paper claim should not be reproduced merely by matching nominal
parameter count or using a paper-like 15-class subset. Dataset export,
prepared features, preprocessing, split, seeds, and code are required.

### 19.5 Metric integrity

Reported metrics must come from real model predictions or independently
documented artifact generation. Synthetic or substituted metrics should not
be presented as model outputs.

### 19.6 Confidence

High confidence is not guaranteed correctness. Softmax and XGBoost probabilities
can be poorly calibrated.

## 20. Ethical and responsible presentation

The project should avoid:

- claiming all models achieve 96/99%;
- treating a single within-dataset number as generalizable;
- hiding cross-dataset failures;
- presenting a binary task as paper reproduction;
- substituting or rewriting predictions;
- presenting confidence as accuracy;
- ignoring capture leakage.

Appropriate language:

> “In this experiment and split, the model achieved X% accuracy.”

Instead of:

> “The model achieves X% accuracy everywhere.”

## 21. Reproducibility

### 21.1 Environment

Install dependencies:

```powershell
pip install -r requirements.txt
```

### 21.2 Data

Set extracted dataset paths in `config.yaml`.

### 21.3 Quick pipeline

```powershell
python run_all.py --quick
python -m streamlit run app.py
```

### 21.4 Targeted runs

```powershell
python cross_dataset_runs.py
python cross_dataset_xgb.py
python unicauca_binary_improve.py
```

### 21.5 Tests

```powershell
python -m unittest discover -s tests -v
python -m compileall -q .
```

## 22. Submission report structure

A final document may use:

1. title and student/team details;
2. abstract;
3. introduction;
4. problem statement;
5. objectives;
6. literature review (external sources added/verified separately);
7. datasets;
8. preprocessing;
9. architectures;
10. experiment design;
11. metrics;
12. results tables;
13. discussion;
14. limitations;
15. dashboard;
16. conclusion;
17. future work;
18. references;
19. appendix/code locations.

## 23. Suggested results tables

### Neural packet results

Columns:

- transfer pair;
- model;
- within accuracy;
- within std;
- target accuracy;
- target std;
- macro F1;
- parameters;
- FLOPs;
- inference time.

### XGBoost packet results

Columns:

- transfer pair;
- within accuracy;
- within std;
- target accuracy;
- target std;
- macro F1;
- training seconds;
- inference seconds.

### Unicauca focused binary

Columns:

- task;
- model;
- split;
- test accuracy;
- confidence;
- ECE;
- limitations.

## 24. Possible viva/interview questions

### How is accuracy calculated?

Correct predictions divided by total predictions:
`accuracy_score(labels, predictions)`.

### How is macro F1 calculated?

Per-class precision/recall/F1 is calculated and the class scores are averaged
equally.

### What is balanced accuracy?

Average recall across classes.

### How is confidence calculated?

Neural: maximum softmax probability. XGBoost: maximum `predict_proba()`.

### What is ECE?

Weighted mismatch between average confidence and observed correctness across
confidence bins.

### Why does cross-dataset differ?

Dataset/capture/feature distributions and label/domain shifts.

### Why bidirectional pairs?

To show transfer asymmetry and avoid assuming source/target interchangeability.

### Why XGBoost?

It is a classical tabular ensemble distinct from DSC/baseline neural models.

### Why not compare parameters/FLOPs directly?

XGBoost tree structure, split counts, boosting iterations, and hardware
execution do not map directly to neural parameters/FLOPs.

### What is SHAP?

A feature-attribution explanation for an individual prediction/output.

### What is dataset shift?

A mismatch between source training/distribution and target/deployment
distribution.

### What is capture leakage?

A model can learn capture/file identity or capture-specific patterns rather
than general application behavior.

## 25. Conclusion

The project implements a DSC-CNN, standard CNN baseline, packet
cross-dataset experiments, XGBoost comparison, Unicauca experiments,
confidence/calibration reporting, SHAP, and a Streamlit dashboard.

It demonstrates that within-dataset and cross-dataset performance are distinct
and that one aggregate accuracy should not represent every model/task.
The strongest presentation is precise:

- name dataset and task;
- name model;
- name within versus target metric;
- report seed variance;
- disclose limitations;
- do not claim exact paper reproduction without exact protocol.

## 26. Future work

Potential extensions:

- domain adaptation;
- stronger leave-capture/file-out splits;
- calibrated confidence;
- robust domain-shift benchmarks;
- SHAP on XGBoost and neural models;
- MLP or additional classical baselines;
- larger independently collected target datasets;
- uncertainty intervals;
- reproducible container/environment;
- exact paper protocol if prepared artifacts become available;
- model cards and data cards.
