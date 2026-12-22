# Project Guide

## 1. Project summary

This repository studies network traffic classification under dataset shift.
The implemented work has three main areas:

1. A reconstructed **Unicauca** flow-classification task.
2. A bidirectional packet-level transfer experiment between
   **UTMobileNet2021** and **5G-Traffic**.
3. A Streamlit dashboard that presents saved results, sample predictions,
   confidence, calibration, and SHAP explanations.

The primary neural comparison is:

- **LightweightDSCCNN**: depthwise-separable 1-D convolution.
- **BaselineCNN**: conventional 1-D convolution.

A classical **XGBoost** classifier is included for packet-transfer
comparison and a focused two-class Unicauca task. Neural parameter counts
and FLOPs are not directly comparable to tree count or structure.

## 2. Repository map

| Path | Purpose |
|---|---|
| `app.py` | Streamlit dashboard and saved-artifact loader |
| `models/baseline_cnn.py` | Conventional 1-D CNN baseline |
| `models/lightweight_dsc.py` | Depthwise-separable 1-D DSC-CNN |
| `utils/preprocess.py` | Dataset discovery, label mapping, feature selection, and transformers |
| `train_and_eval.py` | Shared label encoding, neural training, metrics, and efficiency helpers |
| `cross_dataset_runs.py` | Five-seed neural UTMobileNet2021/5G bidirectional experiment |
| `cross_dataset_xgb.py` | Five-seed XGBoost UTMobileNet2021/5G comparison |
| `unicauca_reproduction.py` | Group-aware reconstructed many-class Unicauca neural experiment |
| `unicauca_binary_improve.py` | Balanced Netflix versus YouTube Unicauca XGBoost task |
| `run_all.py` | Bounded quick reproduction pipeline |
| `generate_final_reports.py` | Generates final neural/cross-dataset report tables |
| `diagnose_unicauca.py` | Audits and diagnoses the reconstructed Unicauca task |
| `explainability_v2.py` | Generates SHAP and consistency artifacts |
| `write_v2_summary.py` | Writes the final result summary |
| `config.yaml` | Dataset locations and global experiment settings |
| `experiment_config.json` | Source/target packet-transfer specification |
| `tests/` | Unit and artifact tests |
| `PROJECT_REPORT.md` | Detailed project report |
| `PROJECT_GUIDE.md` | This operating and code guide |
| `README.md` | Short setup and launch instructions |
| `results-final-v2/` | Current saved final report, checkpoints, transforms, and charts |
| `results-unicauca-binary/` | Saved binary Unicauca XGBoost artifacts |

## 3. Required data

The datasets are not committed to this repository. Configure paths in
`config.yaml` before running experiments.

### 3.1 Unicauca

The default location is:

```text
E:\mini project\Dataset\Unicauca dataset
E:\mini project\Dataset\Unicauca dataset\Unicauca-dataset-April-June-2019-Network-flows.csv
```

The input must contain `web_service` and `flow_key`. Flow keys are excluded
from model features and used for group-aware splitting. Identifiers and
timestamp-like columns are also excluded.

### 3.2 UTMobileNet2021

The default location is:

```text
E:\mini project\Dataset\UTMobileNet2021\UTMobileNet2021
```

The loader recursively finds CSV/TSV/ZIP inputs and recognizes labels from
lowercase filename prefixes such as `netflix_` and `youtube_`.

### 3.3 5G-Traffic

The default location is:

```text
E:\mini project\Dataset\5G_Traffic_Datasets
```

The loader recognizes labels from parent directories:

| Capture label | Project label |
|---|---|
| `Netflix` | `netflix` |
| `YouTube` | `youtube` |
| `YouTube_Live` | `youtube` |

The final five-seed packet experiments cap each class at 2,000 source/target
rows. Some record-location diagnostics indicate that the 5G Netflix scope
may come from a limited capture source, so this is a dataset-shift limitation
and should not be treated as broad real-world proof.

## 4. Environment setup

Use the project virtual environment or create a new isolated environment.

```powershell
cd "E:\mini project\repo"
& "E:\mini project\.venv314\Scripts\python.exe" -m pip install -r requirements.txt
```

The dependency list includes PyTorch, NumPy, pandas, scikit-learn, XGBoost,
SHAP, LIME, Matplotlib, seaborn, Streamlit, joblib, and PyYAML.

When moving to another machine, update all absolute dataset paths in
`config.yaml`. Python package versions can affect XGBoost/SHAP behavior;
record the working environment before submitting or publishing results.

## 5. Running the dashboard

Start Streamlit from the repository root:

```powershell
cd "E:\mini project\repo"
& "E:\mini project\.venv314\Scripts\python.exe" -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Open `http://localhost:8501`.

The dashboard loads artifacts from `results-final-v2/report` by default.
Set `PROJECT_RESULTS_ROOT` to use a different results directory:

```powershell
$env:PROJECT_RESULTS_ROOT = "E:\other-results"
& "E:\mini project\.venv314\Scripts\python.exe" -m streamlit run app.py
```

Dashboard controls:

- **Dataset task**: Unicauca, UTMobileNet2021, or 5G.
- **Model**: DSC-CNN, Baseline, or XGBoost.
- **Overview**: concise purpose and setup.
- **Results**: accuracy, confidence, calibration, and saved aggregate metrics.
- **Try a sample**: navigate saved test rows for neural and XGBoost models.
- **Explain prediction**: SHAP for saved neural/XGBoost examples.
- **Research findings**: within-dataset and target-transfer comparisons.
- **Glossary**: beginner-friendly traffic and experiment definitions.

The dashboard assumes that the saved artifacts already exist. Missing
checkpoints or evaluation files produce an explicit Streamlit error rather
than fabricated metrics.

### 5.1 How to explain the dashboard to a non-specialist

The project classifies network traffic. A new traffic record does not normally
arrive with a label such as `DHCP` or `DNS`; the label is known for training and
evaluation examples, while the model must predict the label for an unseen row.
The loader extracts numerical/categorical traffic features (for example packet,
protocol, timing, and flow information), applies the saved source-fitted
transformer, and passes the resulting vector to the selected model.

For a neural model, the learned **parameters** are its trainable weights and
biases. Each layer combines input values with these parameters, detects useful
patterns, and passes the result to the next layer. The final layer produces a
score/probability for each class; the class with the highest score is the
prediction. Parameters are not the same as input features, examples, classes,
or predictions.

**FLOPs/sample** estimates how many floating-point mathematical operations are
needed for one neural prediction. It is a computational-cost indicator, not a
prediction-quality score and not the parameter count. Lower FLOPs generally
means less computation, although actual time also depends on the hardware and
implementation. XGBoost is a tree model, so its tree structure should not be
compared directly with neural parameter or FLOP counts.

For the current saved artifacts, efficiency is architecture- and task-specific:

| Task/model | Trainable parameters | Approximate FLOPs/sample |
|---|---:|---:|
| Packet DSC-CNN | 11,650 | 109,952 |
| Packet Baseline CNN | 37,666 | 370,112 |
| Unicauca DSC-CNN | 29,581 | 1,042,944 |
| Unicauca Baseline CNN | 55,597 | 3,436,416 |

The dashboard's `Parameters` card is the total number of trainable weights and
biases for the selected neural checkpoint. The `FLOPs/sample` card is the
estimated forward-pass work for one sample. These values can change when the
dataset, feature dimension, or model architecture changes.

## 6. Running experiments

Run the complete bounded pipeline:

```powershell
cd "E:\mini project\repo"
& "E:\mini project\.venv314\Scripts\python.exe" run_all.py --quick
```

`run_all.py --quick` performs:

1. A 200-row-per-class Unicauca reconstruction for 12 epochs.
2. Five-seed bidirectional DSC/baseline packet evaluation.
3. Five-seed bidirectional XGBoost packet evaluation.
4. Final report generation.
5. Unicauca diagnosis.
6. Explainability report generation.
7. Final summary generation.
8. Unit test discovery.
9. Python compile validation.

Set `PROJECT_RESULTS_ROOT` before `run_all.py` to redirect all child scripts:

```powershell
$env:PROJECT_RESULTS_ROOT = "E:\mini project\repo\results-custom"
& "E:\mini project\.venv314\Scripts\python.exe" run_all.py --quick
```

Individual scripts can also be run directly:

```powershell
& "E:\mini project\.venv314\Scripts\python.exe" unicauca_reproduction.py --per-class-cap 200 --epochs 12
& "E:\mini project\.venv314\Scripts\python.exe" cross_dataset_runs.py
& "E:\mini project\.venv314\Scripts\python.exe" cross_dataset_xgb.py
& "E:\mini project\.venv314\Scripts\python.exe" unicauca_binary_improve.py
& "E:\mini project\.venv314\Scripts\python.exe" generate_final_reports.py
& "E:\mini project\.venv314\Scripts\python.exe" diagnose_unicauca.py
& "E:\mini project\.venv314\Scripts\python.exe" explainability_v2.py
& "E:\mini project\.venv314\Scripts\python.exe" write_v2_summary.py
```

Run tests:

```powershell
& "E:\mini project\.venv314\Scripts\python.exe" -m unittest discover -s tests -v
```

## 7. Preprocessing and leak prevention

`utils/preprocess.py` provides:

- CSV, TSV, and ZIP discovery;
- delimiter detection;
- label inference from filename, parent directory, or label column;
- label-map application;
- row caps;
- canonical/common feature selection;
- numeric/categorical type handling;
- source-fitted transformation.

Numeric features use median imputation followed by standardization. Categorical
features use constant imputation and one-hot encoding with unknown-category
handling. The transformer is fitted on source training data and later applied
to source holdout and target data. Target data does not participate in fitting
the preprocessing pipeline.

Unicauca uses `flow_key` as a group to reduce leakage across train, validation,
and test splits. IDs, addresses, ports, flow start/end fields, web-service
labels, categories, and other explicitly excluded fields are not model inputs.

## 8. Neural architecture

### 8.1 DSC-CNN

`models/lightweight_dsc.py` implements a 1-D depthwise-separable classifier.
Depthwise separable convolution separates:

1. a depthwise channel filter; and
2. a pointwise `1 x 1` channel combination.

This normally reduces parameters and operations compared with ordinary full
convolution. The implementation also uses pooling, normalization, activations,
dropout, and a final projection.

### 8.2 Baseline CNN

`models/baseline_cnn.py` is the conventional convolution comparison. It uses
ordinary convolution stages rather than depthwise followed by pointwise
convolution. The baseline and DSC checkpoints are saved at the same seed
locations and evaluated with the same source split and preprocessing rules.

### 8.3 Training

`train_and_eval.py` uses:

- PyTorch `TensorDataset` and `DataLoader`;
- shuffled batches;
- Adam;
- weighted cross-entropy;
- fixed seeds;
- CPU execution;
- 10 epochs and batch size 128 in the packet experiment;
- configurable Unicauca epochs and early stopping.

Packet experiments use 5 seeds: `0, 1, 2, 3, 4`.

## 9. Packet cross-dataset tasks

The bidirectional experiment is:

| Source | Target |
|---|---|
| UTMobileNet2021 | 5G-Traffic |
| 5G-Traffic | UTMobileNet2021 |

For each direction and seed:

1. select `netflix` and `youtube`;
2. split the source with 20% test/80% train stratified split;
3. fit preprocessing on source training rows;
4. transform source holdout and the target;
5. train one DSC-CNN or BaselineCNN;
6. evaluate source holdout and unchanged target data;
7. save model, transformer, features, labels, and efficiency metrics.

Within-dataset means source holdout performance. Target accuracy means
training on the source and testing on the complete/evaluated target scope.
These values must not be reported as one combined accuracy.

## 10. XGBoost tasks

`cross_dataset_xgb.py` applies XGBoost to the same packet datasets and
bidirectional tasks using five seeds. The implementation uses:

- binary logistic objective;
- 300 estimators;
- maximum depth 6;
- learning rate 0.08;
- 0.9 row/column subsampling;
- minimum child weight 2;
- lambda regularization;
- histogram tree method;
- per-seed random state.

`unicauca_binary_improve.py` is a separate focused Unicauca experiment:

- labels normalized to Netflix/YouTube;
- classes balanced to the smaller class count;
- `flow_key` group split;
- XGBoost;
- 500 estimators;
- maximum depth 8;
- learning rate 0.05.

It is a focused binary task, not evidence for the reconstructed many-class
Unicauca task or exact reproduction of an external paper.

## 11. Metrics

Accuracy is the fraction of correct predictions.

Balanced accuracy averages recall over classes. Macro F1 calculates precision,
recall, and F1 per class and averages the class values equally.

The predicted-Netflix fraction is the fraction of predictions assigned to
class `0`/`netflix`. In a binary class-collapse failure, 0.0 or 1.0 can reveal
that the model predicts nearly only one class even if accuracy appears 50%.

For neural predictions:

- softmax converts logits into class probabilities;
- confidence is the largest class probability;
- ECE bins predictions by confidence and compares average confidence with
  observed accuracy inside each bin;
- lower ECE indicates better calibration but does not prove calibration outside
  the tested distribution.

## 12. Saved artifacts

### Neural packet results

```text
results-final-v2/report/cross_dataset/evaluation.json
results-final-v2/report/cross_dataset/<pair>/<model>/seed_<n>/model.pt
results-final-v2/report/cross_dataset/<pair>/<model>/seed_<n>/transformer.joblib
results-final-v2/report/cross_dataset/<pair>/<model>/seed_<n>/sample_data.npz
```

### XGBoost packet results

```text
results-final-v2/report/cross_dataset_xgb/evaluation.json
results-final-v2/report/cross_dataset_xgb/<pair>/xgboost/seed_<n>/model.joblib
results-final-v2/report/cross_dataset_xgb/<pair>/xgboost/seed_<n>/transformer.joblib
results-final-v2/report/cross_dataset_xgb/<pair>/xgboost/seed_<n>/sample_data.npz
```

### Unicauca neural results

```text
results-final-v2/report/unicauca/evaluation.json
results-final-v2/report/unicauca/<model>/seed_<n>/model.pt
```

### Focused Unicauca XGBoost

```text
results-unicauca-binary/result.json
results-unicauca-binary/model.joblib
results-unicauca-binary/transformer.joblib
results-unicauca-binary/sample_data.npz
results-unicauca-binary/feature_names.json
```

Saved checkpoints may be loaded with `torch.load(..., weights_only=False)` and
joblib for XGBoost. Use the matching feature transformer before generating
predictions on a new row.

## 13. Explainability

SHAP is available in the dashboard for saved test rows:

- neural explanations use a kernel SHAP wrapper around the selected output
  probability;
- XGBoost explanations use `TreeExplainer`;
- bars show the estimated feature contribution for the selected saved row.

SHAP is explanatory, not causal. Positive values generally push the selected
class output upward; negative values push it downward. It does not prove that
the learned shortcut is correct or benign.

## 14. Scope and limitations

Do not report the following claims as universally validated:

- a single universal accuracy across every dataset;
- exact reproduction of an external paper if the exact prepared notebook or
  dataset pipeline is unavailable;
- real-world generalization from one or two local datasets;
- calibrated confidence after dataset shift;
- XGBoost and neural performance as directly comparable architecture costs.

Important cautions:

- source and target distributions can differ strongly;
- some 5G files and capture identities are concentrated;
- Unicauca flow splitting must remain group-aware;
- labels from external sources may use different conventions;
- high Unicauca accuracy does not imply packet-transfer accuracy;
- a 50% cross-dataset accuracy can result from class collapse.

## 15. Troubleshooting

### Dashboard reports missing artifacts

Run `run_all.py --quick`, or run the specific scripts that create the missing
file. Confirm `PROJECT_RESULTS_ROOT` has not redirected the app to a different
directory.

### Streamlit port is already in use

Choose another port:

```powershell
& "E:\mini project\.venv314\Scripts\python.exe" -m streamlit run app.py --server.port 8502
```

### Dataset path not found

Check `config.yaml`, drive letters, extracted folder names, and ZIP fallbacks.
The loaders also require the label-bearing filename or directory conventions
described in Section 3.

### Port or process verification

Check whether the app responds:

```powershell
Invoke-WebRequest -Uri "http://localhost:8501" -UseBasicParsing
```

### Import/package error

Activate or explicitly call the project environment:

```powershell
& "E:\mini project\.venv314\Scripts\python.exe" -c "import torch, streamlit, xgboost, shap; print('Dependencies OK')"
```
