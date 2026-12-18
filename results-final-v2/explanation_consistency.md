# SHAP and LIME ranking consistency

LIME artifact check: earlier saved XAI counts were UTMobileNet2021={'correct': 1, 'misclassified': 0} and 5G={'correct': 1, 'misclassified': 1}. The fresh 5G-trained in-domain checkpoint had 798 correct and 2 incorrect predictions among 800 held-out rows. That did not provide 5 errors. To provide the requested per-domain count without using training examples, this run uses the UTMobile-trained DSC checkpoint on held-out UTMobile rows and 5G target rows (same checkpoint in both domains); it generates 5 correct and 5 misclassified explanations per domain and saves the top 10 feature attributions per sample.

| method | k | effective_k | shared_feature_count | jaccard | overlap_count | union_count |
| --- | --- | --- | --- | --- | --- | --- |
| SHAP | 3 | 3 | 5 | 1.0 | 3 | 3 |
| LIME | 3 | 3 | 5 | 1.0 | 3 | 3 |
| SHAP | 5 | 5 | 5 | 1.0 | 5 | 5 |
| LIME | 5 | 5 | 5 | 1.0 | 5 | 5 |
| SHAP | 10 | 5 | 5 | 1.0 | 5 | 5 |
| LIME | 10 | 5 | 5 | 1.0 | 5 | 5 |

SHAP uses 5 ranked feature scores for UTMobileNet2021 and 5 for 5G; same UTMobile-trained checkpoint, 10 evaluation rows and 8 training-background rows per domain. Shared feature universe for SHAP Jaccard: 5 names. LIME training background: 3200 rows for each domain from the UTMobile source-train partition. LIME used 1,000 perturbations per explained sample. Requested k values are capped to the number of shared feature names; effective k and feature-universe sizes are shown in the table.

Per-sample outputs: `lime_explanations/utmobilenet2021_lime.json` and `lime_explanations/5g_lime.json`.
