# Unicauca result diagnosis

All counts and scores below were computed in this run. The sample cap is 200 rows per `web_service`; the split is grouped by `flow_key` (seed 0 for the diagnostic baseline; seeds 0, 1, 2 for top-K models). Preprocessing is fitted on each source-train partition only.

## Same-split label distribution (seed 0)

| label | raw_dataset_count | sampled_count | train_count | validation_count | test_count |
| --- | --- | --- | --- | --- | --- |
| Google | 569828 | 200 | 127 | 31 | 42 |
| DNS | 419915 | 200 | 127 | 33 | 40 |
| TLS | 259590 | 200 | 117 | 34 | 49 |
| Unknown | 249071 | 200 | 128 | 26 | 46 |
| Microsoft | 172392 | 200 | 130 | 35 | 35 |
| HTTP | 152705 | 200 | 136 | 33 | 31 |
| Facebook | 120849 | 200 | 123 | 30 | 47 |
| Amazon | 87575 | 200 | 125 | 29 | 46 |
| GoogleServices | 87478 | 200 | 124 | 31 | 45 |
| BitTorrent | 70757 | 200 | 121 | 36 | 43 |
| YouTube | 55847 | 200 | 122 | 30 | 48 |
| Messenger | 45168 | 200 | 122 | 34 | 44 |
| HTTP_Proxy | 33853 | 200 | 128 | 33 | 39 |
| Office365 | 24471 | 200 | 136 | 28 | 36 |
| NetBIOS | 24016 | 200 | 123 | 29 | 48 |
| WhatsApp | 23816 | 200 | 122 | 31 | 47 |
| IMO | 22858 | 200 | 124 | 37 | 39 |
| GMail | 20728 | 200 | 127 | 27 | 46 |
| Dropbox | 19239 | 200 | 125 | 32 | 43 |
| Cloudflare | 16929 | 200 | 129 | 30 | 41 |

Labels with fewer than 10 samples: 29 in the capped sample; 29 by full raw dataset counts. Majority-class test accuracy: 1.4046% (52/3702).

## Model metrics

| experiment | model | seed_count | accuracy_mean | accuracy_std | macro_precision_mean | macro_precision_std | macro_recall_mean | macro_recall_std | macro_f1_mean | macro_f1_std | confusion_matrices |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all-141-label RandomForest | RandomForest (200 trees) | 1 | 0.7179902755267423 | 0.0 | 0.6170089510204688 | 0.0 | 0.6007922264323791 | 0.0 | 0.6010578015723629 | 0.0 | not requested for RandomForest |
| top-10 | dsc | 3 | 0.3358333333333334 | 0.044814432199162514 | 0.34275770294126945 | 0.0839784968536862 | 0.33605638319592196 | 0.038425236891271954 | 0.2859054399237647 | 0.041947046761908295 | results-final-v2/unicauca_diagnosis/10/dsc/seed_*/confusion_matrix.csv |
| top-10 | baseline | 3 | 0.3541666666666667 | 0.03502974926163951 | 0.32423898146281244 | 0.0640940236892199 | 0.3474345087755673 | 0.024037407860926778 | 0.2843966006088832 | 0.032855764524705344 | results-final-v2/unicauca_diagnosis/10/baseline/seed_*/confusion_matrix.csv |
| top-15 | dsc | 3 | 0.2608153654985697 | 0.00976368566094121 | 0.23346455242813405 | 0.03338677527273299 | 0.25774809547678434 | 0.00392144673514596 | 0.2018650020569371 | 0.008040958094175257 | results-final-v2/unicauca_diagnosis/15/dsc/seed_*/confusion_matrix.csv |
| top-15 | baseline | 3 | 0.2813885984800801 | 0.030474852434396172 | 0.25889670666246306 | 0.02650034651315106 | 0.2806216432858009 | 0.02714373796201696 | 0.21660661030765604 | 0.030381492097853343 | results-final-v2/unicauca_diagnosis/15/baseline/seed_*/confusion_matrix.csv |

Top-K confusion matrices are saved per model and seed at the paths shown in the table; their class order is in each `evaluation.json`.

## Plain-language conclusion (numbers only)

- On the seed-0 group split, the majority-class test accuracy was 1.40%; the 200-tree RandomForest reached 71.80% accuracy and 0.6011 macro-F1.
- The sampled dataset has 29 labels with fewer than 10 samples (29 such labels in raw dataset counts); capped rows are 18,586 across 141 labels.
- Compare the top-10/top-15 model metrics against that same-split RandomForest and majority baseline; the values describe this capped experiment, not the paper's protocol.
