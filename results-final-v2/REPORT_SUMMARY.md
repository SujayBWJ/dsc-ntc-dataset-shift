# Report summary

## Experimental setup

- Datasets: Unicauca (141 observed `web_service` labels), UTMobileNet2021 (Netflix and YouTube), and 5G (Netflix and YouTube; YouTube Live merged).
- Unicauca: 18,586 capped rows from 2,704,839 source rows; 3 seeds; group split by `flow_key`; cap=200 per label.
- Packet data: 2,000 packet rows per class for each domain; 5 seeds per transfer direction; labels and sampled counts are recorded in `report/cross_dataset/evaluation.json`.
- Numeric scaling and categorical encoding were fitted on source training data only.

## Within-dataset results

| Dataset/task | Model | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | --- | --- | --- | --- | --- |
| Unicauca all-141 labels | dsc | 12.83% ± 1.64% | 5.60% ± 0.65% | 9.74% ± 0.20% | 4.65% ± 0.38% |
| Unicauca all-141 labels | baseline | 14.94% ± 1.06% | 5.62% ± 1.17% | 11.17% ± 0.60% | 5.89% ± 0.94% |
| Unicauca all labels | RandomForest (200 trees) | 71.80% | 61.70% | 60.08% | 60.11% |
| Unicauca top-10 | dsc | 33.58% ± 4.48% | 34.28% ± 8.40% | 33.61% ± 3.84% | 28.59% ± 4.19% |
| Unicauca top-10 | baseline | 35.42% ± 3.50% | 32.42% ± 6.41% | 34.74% ± 2.40% | 28.44% ± 3.29% |
| Unicauca top-15 | dsc | 26.08% ± 0.98% | 23.35% ± 3.34% | 25.77% ± 0.39% | 20.19% ± 0.80% |
| Unicauca top-15 | baseline | 28.14% ± 3.05% | 25.89% ± 2.65% | 28.06% ± 2.71% | 21.66% ± 3.04% |

Seed-0 group split diagnostics: majority-class test accuracy 1.40%; 29 labels had fewer than 10 samples in the capped Unicauca sample (29 in raw counts). RandomForest was evaluated on 3,702 held-out rows. Top-k confusion matrices are saved under `unicauca_diagnosis/top_10/` and `unicauca_diagnosis/top_15/`.

## Cross-dataset results

| Transfer pair | Model | Accuracy | Balanced accuracy | Macro F1 | Predicted Netflix fraction |
| --- | --- | --- | --- | --- | --- |
| utmobilenet2021_to_5g_traffic | dsc | 95.97% ± 0.90% | 95.97% ± 0.90% | 95.96% ± 0.90% | 47.64% ± 1.14% |
| utmobilenet2021_to_5g_traffic | baseline | 79.89% ± 22.24% | 79.89% ± 22.24% | 75.86% ± 27.76% | 65.70% ± 24.90% |
| 5g_traffic_to_utmobilenet2021 | dsc | 64.45% ± 2.62% | 64.45% ± 2.62% | 59.20% ± 4.05% | 85.55% ± 2.63% |
| 5g_traffic_to_utmobilenet2021 | baseline | 65.69% ± 0.23% | 65.69% ± 0.23% | 61.12% ± 0.34% | 84.29% ± 0.27% |

Per-seed baseline spread:
- `utmobilenet2021_to_5g_traffic` baseline accuracy: 55.53%–96.47%; per-seed values: 95.75%, 55.53%, 55.53%, 96.17%, 96.47%.
- `5g_traffic_to_utmobilenet2021` baseline accuracy: 65.58%–66.10%; per-seed values: 65.60%, 65.58%, 66.10%, 65.58%, 65.60%.

5G Netflix originates from one capture file.

## Efficiency

| Dataset/model | Parameters | FLOPs/sample | CPU ms/sample |
| --- | --- | --- | --- |
| Unicauca / DSC-CNN | 29581 | 1042944 | 3.8529 |
| Unicauca / Standard-conv baseline | 55597 | 3436416 | 2.2480 |
| UTMobileNet2021 / DSC-CNN | 11650 | 109952 | 3.7063 |
| UTMobileNet2021 / Standard-conv baseline | 37666 | 370112 | 1.8252 |
| 5G / DSC-CNN | 11650 | 109952 | 3.7096 |
| 5G / Standard-conv baseline | 37666 | 370112 | 1.6427 |

FLOPs are project forward-hook estimates: Conv1d/Linear multiply-add counted as 2 FLOPs per MAC; non-Conv/Linear operations are not counted. The measured DSC models had fewer estimated FLOPs and higher CPU latency; depthwise memory-bound execution is a plausible explanation, not directly profiled.

## Explanation consistency

| Method | Requested k | Effective k | Shared features | Jaccard |
| --- | --- | --- | --- | --- |
| SHAP | 3 | 3 | 5 | 1.0000 |
| LIME | 3 | 3 | 5 | 1.0000 |
| SHAP | 5 | 5 | 5 | 1.0000 |
| LIME | 5 | 5 | 5 | 1.0000 |
| SHAP | 10 | 5 | 5 | 1.0000 |
| LIME | 10 | 5 | 5 | 1.0000 |

SHAP ranks used 10 evaluation samples per domain and 8 background rows. LIME used 10 held-out samples per dataset (5 correct, 5 misclassified), 1,000 perturbations per sample, and the source training partition as its tabular reference data; the exact row count is in each JSON artifact.

## Limitations

# Limitations

- Only the Netflix/YouTube overlap is evaluated across UTMobileNet2021 and 5G.
- Unicauca is not cross-comparable to packet-domain data (flow features vs packet features).
- All 5G Netflix samples originate from one capture file.
- Unicauca was capped at 200 sampled rows per `web_service` class; packet datasets were capped at 2,000 rows per class by the existing loader.
- Unicauca uses 3 seeds; packet cross-dataset experiments use 5 seeds. Prior seed-instability artifact used 10 seeds.
- All model training and CPU timing were run on a single CPU environment; no GPU result is claimed.
- The repository did not include a verified base-paper class list or full reproduction protocol; all 141 observed Unicauca `web_service` labels were used.
- Packet loader caps while traversing files; the sampled rows are not a group-aware or randomized file-level sample. This remains a sampling limitation.

Additional current-run limitations: all 5G Netflix samples came from one capture file; packet sampling was capped by rows during recursive file traversal and was not group-aware; Unicauca uses aggregated flow features while the cross-dataset task uses packet features, so it is not cross-comparable.

## Future work

- Obtain the paper's exact class list, preprocessing code, and train/test protocol before claiming a strict reproduction.
- Repeat packet sampling with file/session-aware splits and broader capture coverage.
- Profile CPU hardware counters to test the memory-bound explanation for depthwise latency.
- Validate explanation ranking stability on larger held-out and background samples.
