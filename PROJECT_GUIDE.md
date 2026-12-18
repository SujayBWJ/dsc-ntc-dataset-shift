# Project Guide: DSC-NTC Dataset Shift

This document explains the repository so that a teammate or another LLM can trace
the project from raw datasets through training, evaluation, XGBoost comparison,
saved artifacts, and the dashboard.

## 1. Project in one paragraph

The project studies network traffic classification under dataset shift. It
compares a depthwise-separable-convolution CNN (DSC-CNN) with a conventional
CNN baseline and, in the packet-transfer experiments, XGBoost. The packet
experiments use UTMobileNet2021 and 5G traffic and evaluate both within-dataset
holdouts and bidirectional cross-dataset transfer. Unicauca is handled separately;
its repository includes a large-class reconstruction and focused two-class
experiments.

## 2. Repository layout

| Path | Role |
|---|---|
| `app.py` | Streamlit dashboard |
| `models/lightweight_dsc.py` | DSC-CNN implementation |
| `models/baseline_cnn.py` | conventional CNN implementation |
| `utils/preprocess.py` | dataset loading and feature transformation helpers |
| `train_and_eval.py` | shared neural experiment/training/evaluation code |
| `cross_dataset_runs.py` | five-seed DSC/baseline packet cross-dataset experiment |
| `cross_dataset_xgb.py` | XGBoost packet cross-dataset experiment |
| `unicauca_reproduction.py` | reconstructed Unicauca model experiment |
| `unicauca_binary_improve.py` | focused binary XGBoost experiment |
| `run_all.py` | bounded orchestration entry point |
| `config.yaml` | dataset paths and global settings |
| `experiment_config.json` | source/target packet experiment configuration |
| `tests/` | unit tests |
| `results-final-v2/` | saved evaluation JSON, checkpoints, reports, and explainability files |

Datasets and research PDFs are intentionally not assumed to be in this repository.
The project README and `config.yaml` explain machine-specific dataset paths.

## 3. Data and task boundaries

### 3.1 UTMobileNet2021 and 5G

The packet-level task is primarily binary.

UTMobileNet2021 labels are inferred from CSV filename prefixes. 5G labels are
inferred from parent directories. One 5G live label is mapped to the corresponding
selected label.

The packet loader derives or selects canonical features and caps rows per class.
Shared source/target features are identified so the source transformer can be
applied to the target dataset.

### 3.2 Unicauca

There are multiple distinct Unicauca tasks in the repository:

1. A reconstructed many-class task.
2. A focused binary task.
3. Paper-style reproduction attempts in other scripts.

These must not be described as equivalent.

## 4. Dataset loading and preprocessing

`utils/preprocess.py` contains the reusable loader and feature transformer.

Important responsibilities:

- locate CSV/TSV or ZIP inputs;
- detect delimiters;
- infer labels from a label column, parent directory, or filename;
- apply label maps;
- cap rows per class;
- derive canonical packet features;
- identify common numeric/categorical features across datasets;
- create source-fitted transformations.

`create_feature_transformer()` uses a `ColumnTransformer`:

- numeric columns: median imputation and `StandardScaler`;
- categorical columns: constant imputation and one-hot encoding;
- unknown target categories can be handled safely.

The source-side transformer is fitted on source training data and is then applied
to source test data and target data. This prevents target data and target test
labels from influencing the fitted source preprocessing.

For a new dataset run, inspect `utils/preprocess.py` and `config.yaml` rather
than assuming every CSV schema is identical.

## 5. Neural models

### 5.1 DSC-CNN

`models/lightweight_dsc.py` implements a 1-D depthwise-separable CNN.

Depthwise separable convolution separates:

1. a depthwise convolution, which applies convolution within channels; and
2. a pointwise 1x1 convolution, which combines channels.

This usually reduces parameters and operations compared with ordinary full
convolutions. The implementation is 1-D because tabular traffic features are
represented as an input sequence/channel rather than as an image.

The exact architecture includes:

- 1-D DSC blocks;
- Inception-style branches;
- GroupNorm;
- ReLU activations;
- adaptive pooling;
- dropout;
- final classification projection.

### 5.2 Standard CNN baseline

`models/baseline_cnn.py` implements conventional 1-D convolution stages intended
to provide a standard CNN comparison. It is not simply a renamed DSC model:
it uses ordinary convolutions rather than depthwise followed by pointwise
convolutions.

The project attempts to keep stages comparable, but parameter counts and FLOPs
must still be interpreted according to the implementations actually in the
repository.

### 5.3 MLP

An MLP is a fully connected neural network. It was considered as an alternative
third model, but XGBoost was selected for the implemented third-model
comparison. If asked why XGBoost was used: the project features are tabular,
XGBoost is a meaningfully different classical ensemble approach, and neural
parameters/FLOPs are not directly comparable to tree structure.

## 6. Neural training

Shared neural training in `train_and_eval.py` uses:

- PyTorch `TensorDataset` and `DataLoader`;
- shuffled training batches;
- Adam;
- cross-entropy loss;
- class weights to account for class imbalance;
- a fixed or supplied random seed;
- CPU or configured device.

The training loop:

1. convert features/labels to tensors;
2. zero gradients;
3. forward pass;
4. calculate cross entropy;
5. backpropagate;
6. update parameters;
7. repeat for the configured epochs.

The packet runner `_train_model()` in `train_and_eval.py` should be inspected
for exact learning rate, batch size, epochs, and device behavior.

## 7. Packet cross-dataset experiment

`cross_dataset_runs.py` evaluates DSC-CNN and the baseline bidirectionally:

- UTMobileNet2021 → 5G-Traffic;
- 5G-Traffic → UTMobileNet2021.

For each seed:

1. select the two applications in scope;
2. split the source dataset into train/test;
3. fit source preprocessing on source training data;
4. transform source test and target data;
5. train on source train data;
6. evaluate on source holdout;
7. evaluate unchanged on target data;
8. save model/checkpoint and sample arrays.

Five seeds are used for the packet result. Summary JSON contains:

- per-seed rows;
- mean;
- standard deviation;
- minimum;
- maximum;
- efficiency values.

## 8. XGBoost experiment

`cross_dataset_xgb.py` is the third-model packet experiment.

For every seed it:

1. performs a source train/test split;
2. fits source preprocessing;
3. creates an `XGBClassifier`;
4. trains on source train data;
5. predicts source test rows;
6. predicts target rows;
7. calculates accuracy, balanced accuracy, macro F1, and selected-class fraction;
8. saves seed model, transformer, feature names, and test samples.

The XGBoost configuration is documented in the script:

- binary logistic objective;
- 300 estimators;
- maximum depth 6;
- learning rate 0.08;
- subsampling and column subsampling;
- histogram tree method;
- fixed seed.

XGBoost timing is reported as training/inference seconds. Neural
parameters/FLOPs are not directly comparable to tree count/structure.

## 9. Accuracy and other metrics

The neural `_evaluate()` function in `train_and_eval.py` is a good code location
for metric questions.

Accuracy is:

\[
\text{Accuracy} = \frac{\text{correct predictions}}{\text{total predictions}}
\]

In code, scikit-learn's `accuracy_score(labels, predictions)` implements this.

Balanced accuracy is scikit-learn's per-class recall average, including class
balance. Macro precision/recall/F1 are computed with
`precision_recall_fscore_support(..., average="macro", zero_division=0)`.

The confusion matrix shows:

- rows: true classes;
- columns: predicted classes;
- diagonal: correct predictions;
- off-diagonal: mistakes.

The selected-class fraction is simply the fraction of predictions assigned to
the selected reference class when that class exists.

Accuracy should not be used alone for every claim:

- with severe imbalance, majority prediction can look plausible;
- macro metrics treat rare classes more equally;
- target/cross-dataset accuracy should not be conflated with within-dataset
  holdout accuracy;
- capture/domain leakage can inflate or deflate results.

## 10. Confidence and calibration

For neural predictions, `predict_probabilities()` applies softmax to logits and
`predict()` takes the highest probability.

Mean confidence is the average maximum softmax probability.

ECE (Expected Calibration Error) is calculated by:

1. grouping predictions into confidence bins;
2. calculating mean confidence in each bin;
3. calculating observed correctness in each bin;
4. weighting the absolute gap by bin fraction.

Lower ECE generally means confidence is better aligned with correctness.
Confidence minus accuracy is a simpler aggregate gap and can be positive or
negative.

Softmax confidence is not automatically reliable probability. Temperature
scaling/calibration should be evaluated on a separate calibration set. The
dashboard does not claim guaranteed future calibration.

For XGBoost, `predict_proba()` supplies class probabilities; the saved
Unicauca binary result includes mean confidence, sample accuracy, confidence
minus accuracy, and ECE.

## 11. Unicauca experiments

### 11.1 Reconstructed neural run

`unicauca_reproduction.py` reads the local Unicauca CSV in chunks, samples rows,
removes identifier/time/target-adjacent columns, transforms features, creates
group-aware partitions, and trains DSC/baseline.

Group splitting uses `flow_key` to reduce flow leakage between partitions.

If asked about a poor saved 141-class result, explain that it is a
reconstructed task and not the paper's exact prepared 15-class experiment.

### 11.2 Focused binary XGBoost

`unicauca_binary_improve.py`:

1. reads the local Unicauca CSV;
2. filters the selected labels;
3. balances the two classes;
4. transforms features;
5. uses `GroupShuffleSplit` by `flow_key`;
6. trains XGBoost;
7. exports model, transformer, test samples, feature names, and metrics.

The saved focused binary test result is around 97.45% in the repository artifacts.
This is a focused binary task. It must not be presented as exact paper
reproduction or as 141-class Unicauca accuracy.

## 12. SHAP explainability

The dashboard's SHAP tab uses:

- neural/DSC saved checkpoints and `KernelExplainer` for the neural sample view;
- XGBoost saved checkpoints and `TreeExplainer` for XGBoost;
- a selected saved test row;
- feature names associated with the saved transformed data.

SHAP values estimate how each input feature changes the model output for the
selected prediction relative to a baseline.

SHAP should be described as an explanation aid:

- it is sensitive to correlated features;
- it does not prove causation;
- a high absolute SHAP value means high influence for that prediction/output,
  not necessarily real-world importance.

## 13. Dashboard

`app.py` uses Streamlit.

Tabs:

- **Overview:** task/model summary and beginner navigation.
- **Results:** saved metrics and confidence/calibration cards.
- **Try a sample:** selected test row, prediction, true label, confidence,
  and correct/incorrect status.
- **Explain prediction:** SHAP for neural or XGBoost saved samples.
- **Research findings:** within-dataset and cross-dataset comparisons,
  including XGBoost.
- **Glossary:** plain-English terms.

### 13.1 Overview tab

**Purpose:** orient the user before they interpret individual metrics.

The Overview tab:

1. shows the dashboard title and startup instructions;
2. summarizes the currently selected dataset and model;
3. provides a three-step route for using the dashboard;
4. for Unicauca, shows the focused task summary/accuracy;
5. for neural packet datasets, can show within-dataset accuracy, parameter count,
   and FLOPs/sample.

The user should read this tab first because the repository contains several
different tasks. The 97% Unicauca number is not the same task as a 141-class
Unicauca reconstruction or an exact paper reproduction.

Code locations: the `with overview:` block in `app.py`, plus `load_bundle()`
and `load_real_metrics()`.

### 13.2 Results tab

**Purpose:** show aggregate performance and confidence/calibration for the
selected model/task.

For neural DSC-CNN/Baseline selections, the tab can display:

- saved within-dataset or task metrics;
- mean confidence;
- sample accuracy;
- confidence minus accuracy;
- ECE.

For Unicauca XGBoost, the tab loads `results-unicauca-binary/result.json`
and presents the focused binary-task accuracy and saved calibration values.

For packet XGBoost, the tab loads
`results-final-v2/report/cross_dataset_xgb/evaluation.json` and builds a table
of within-dataset and target/cross-dataset accuracy, seed standard deviation,
training time, and inference time.

What to interpret:

- accuracy: fraction of test examples predicted correctly;
- mean confidence: average maximum model probability;
- sample accuracy: correctness on the loaded sample set;
- confidence minus accuracy: aggregate confidence/calibration gap;
- ECE: confidence bin error, generally lower is better.

This tab should not be read as if every metric applies to every task. In
particular, within-dataset and cross-dataset accuracy answer different questions.

Code locations: `with results:` in `app.py`; `load_real_metrics()`;
`confidence_summary()`; `_evaluate()` in `train_and_eval.py`; XGBoost
`_metrics()` and summaries in `cross_dataset_xgb.py`.

### 13.3 Try a sample tab

**Purpose:** inspect one saved test example instead of only looking at aggregate
metrics.

Controls:

- Previous/Next or an example-number control;
- a row index derived from the selected control;
- saved prediction;
- true label;
- model confidence;
- correct/incorrect status.

For neural models, `app.py` loads saved test features/labels and runs the
checkpoint model in inference mode. For XGBoost, it loads the seed-0
`model.joblib`, `sample_data.npz`, and feature names, calls `predict_proba()`,
and derives the selected row.

What to interpret:

- “Predicted class” is the model's answer;
- “True label” is the known answer for that saved row;
- “Confidence” is the model's probability for the selected/predicted answer;
- “Correct/Incorrect” compares prediction and true label.

Changing the example number should change the selected row. It should not change
the aggregate 97% or other overall task metric.

Code locations: `load_bundle()`, `load_xgb_bundle()`, `predict()`,
`predict_probabilities()`, and `with sample:` in `app.py`.

### 13.4 Explain prediction tab

**Purpose:** show which features or feature directions contributed to one
prediction.

Controls:

- selected example number;
- SHAP/TreeSHAP calculation for the chosen row;
- a bar or force-style explanation, depending on implementation.

For neural saved checkpoints, the app uses SHAP/KernelExplainer-like logic in
`explain_sample()` and evaluates the selected probability/output.

For XGBoost, the app uses `shap.TreeExplainer(model)` on saved transformed test
features. For binary XGBoost, SHAP values are interpreted for the selected
predicted/output class.

What to interpret:

- positive values generally push the selected output in a positive direction;
- negative values generally push it in the opposite direction;
- absolute magnitude indicates influence for the selected row/output;
- SHAP does not prove causation;
- correlated features can share or distort explanations.

The tab does not prove that a feature is the real-world cause of traffic
behavior.

Code locations: `explain_sample()` and `with explain:` in `app.py`, and the
SHAP export/usage in `explainability_v2.py` and XGBoost artifact loading.

### 13.5 Research findings tab

**Purpose:** compare experimental scopes and place model results in the project
story.

The tab combines or displays:

- neural within-dataset summaries;
- neural target/cross-dataset summaries;
- XGBoost within-dataset summaries;
- XGBoost target/cross-dataset summaries;
- Unicauca focused XGBoost where included;
- training/inference time for XGBoost.

Users should distinguish:

- within-dataset/source holdout;
- target/cross-dataset;
- bidirectional transfer pairs;
- Unicauca tasks;
- classical XGBoost versus neural DSC/baseline.

The tab also should surface dataset limitations, especially 5G capture
confounding if applicable.

Code locations: `with findings:` in `app.py`,
`results-final-v2/report/cross_dataset/evaluation.json`,
`results-final-v2/report/cross_dataset_xgb/evaluation.json`, and
`results-unicauca-binary/result.json`.

### 13.6 Glossary tab

**Purpose:** explain technical and network terms for a user who is not familiar
with the project.

The glossary should define, for example:

- accuracy;
- confidence;
- ECE;
- balanced accuracy;
- macro F1;
- within-dataset;
- cross-dataset;
- dataset shift;
- SHAP;
- parameters;
- FLOPs;
- packet and flow;
- DHCP, DNS, HTTP/HTTPS, TLS/SSL, NetBIOS, and TCP flags.

Users should open each term and read the short definition and, where provided,
the practical example or interpretation.

Code location: `with glossary:` in `app.py`.

### 13.7 Tab/session caveats

If a tab appears to “not change”:

- verify the sidebar dataset/model selection;
- verify the example-number control and rerun state;
- distinguish “saved aggregate 97%” from “one-row prediction”;
- check that the running Streamlit process is serving the updated repository;
- hard-refresh after code updates;
- for XGBoost SHAP/sample, verify model and `.npz`/JSON artifacts exist.

XGBoost is added to the model selector. For Unicauca XGBoost, the app loads
the focused binary model and samples. For packet XGBoost, the app loads
the seed-0 saved model/sample for the selected transfer pair.

The dashboard's code should be distinguished from the saved experiment:

- the app loads result JSON/checkpoints;
- it does not rerun training merely because a page is opened;
- if an artifact is missing, the app shows an error/stops instead of inventing
  a metric.

## 14. Run pipeline

Typical quick run:

```powershell
pip install -r requirements.txt
python run_all.py --quick
python -m streamlit run app.py
```

`run_all.py --quick`:

1. runs bounded Unicauca reproduction;
2. runs neural cross-dataset experiments;
3. runs XGBoost cross-dataset experiments;
4. generates reports;
5. runs diagnosis/explainability/report writers;
6. runs unit tests and compile-all.

Run scripts directly for targeted debugging.

## 15. Saved artifacts

`PROJECT_RESULTS_ROOT` can redirect result outputs.
The default is `results-final-v2/`.

Common locations:

- `results-final-v2/report/cross_dataset/evaluation.json`;
- `results-final-v2/report/cross_dataset_xgb/evaluation.json`;
- `results-final-v2/report/unicauca/evaluation.json`;
- `results-unicauca-binary/`.

Checkpoints include:

- PyTorch `model.pt`;
- scikit-learn/joblib transformer;
- XGBoost `model.joblib`;
- sample `.npz`;
- feature-name JSON.

An artifact should be considered missing if:

- result JSON is absent;
- checkpoint is absent;
- sample data is absent;
- feature names are absent;
- a test expects the wrong dataset pair.

## 16. Known limitations and responsible statements

Do not claim exact paper reproduction unless:

- exact dataset/export;
- exact prepared features;
- exact class list;
- exact preprocessing;
- exact split and seeds;
- exact code/hyperparameters;
- independent or untouched test protocol

are all available and verified.

The repository has known task boundaries:

- focused Unicauca binary task is not 141-class Unicauca;
- within-dataset accuracy is not cross-dataset target accuracy;
- one 5G selected application is described as capture-confounded in repository analyses;
- cross-dataset reverse-transfer values may indicate severe shift/bias;
- saved hardcoded or synthetic metrics in older artifacts should not be trusted
  over honest reruns.

Example safe phrasing:

> “We evaluated a focused Unicauca binary task and obtained
> 97.45% test accuracy in that protocol. This is not an exact reproduction of
> the paper or a 141-class Unicauca result.”

## 17. Typical instructor questions

### “How do you calculate accuracy?”

Open `train_and_eval.py`, `_evaluate()`, and see
`accuracy_score(labels, predictions)`. Accuracy is correct predictions divided
by total predictions.

### “How do you calculate macro F1?”

Open `_evaluate()` and `precision_recall_fscore_support(...,
average="macro")`, or inspect per-class precision/recall/F1 and average.

### “How does XGBoost differ?”

XGBoost is a classical gradient-boosted decision-tree ensemble. DSC/baseline
are neural networks. It is evaluated on the same packet labels/features/splits
where implemented, but parameter/FLOP metrics are not directly comparable.

### “How does 5G→UTMobileNet differ from UTMobileNet→5G?”

Source and target datasets, preprocessing fit, feature domains, and captures
change. The result must be reported as directional; one direction is not
automatically symmetric.

### “How does the dashboard know a result?”

It loads JSON and saved checkpoints in `app.py`. It does not generally rerun
training when the page loads.

### “What is confidence?”

For neural models, confidence is typically the maximum softmax probability.
For XGBoost, it is the maximum `predict_proba()` value. Confidence is not
proof of correctness.

### “What is SHAP?”

SHAP decomposes a model output into feature contributions for a selected
prediction. It is an explanation aid, not a causal proof.

### “What is dataset shift?”

It is mismatch between training/distribution and deployment/target data.
It can come from different captures, devices, networks, feature distributions,
class mix, or time.

### “What is a flow key?”

It is an identifier used to group related rows/flows. In the Unicauca binary
flow-aware split, it helps keep rows from the same flow from appearing in
multiple partitions.

## 18. Recommended verification before presentation

1. State task, dataset, class count, and split for every number.
2. Distinguish within-dataset, target/cross-dataset, and binary tasks.
3. Report seed mean and standard deviation.
4. Disclose 5G capture limitations.
5. Do not compare exact paper 99.96% unless exact protocol is verified.
6. Do not call a dashboard softmax confidence an accuracy.
7. Ensure repository and dashboard agree with the displayed saved JSON.

## 19. First place to read code

For a fast oral explanation, read in this order:

1. `README.md`;
2. `utils/preprocess.py`;
3. `models/lightweight_dsc.py`;
4. `models/baseline_cnn.py`;
5. `train_and_eval.py`;
6. `cross_dataset_runs.py`;
7. `cross_dataset_xgb.py`;
8. `unicauca_binary_improve.py`;
9. `app.py`;
10. `run_all.py`.
