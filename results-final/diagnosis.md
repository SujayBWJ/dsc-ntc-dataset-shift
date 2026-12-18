# Diagnosis

## Seed instability

The 56% versus 96% packet-level gap is strongly seed-dependent when all five packet features are used. Ten seeds produce DSC cross accuracy from 55.5% to 96.525%, with mean 72.005% and standard deviation 20.921 percentage points. The fair baseline behaves similarly.

SHAP top-5 stabilizes the DSC result at mean 96.05% with standard deviation 1.451 percentage points. SHAP top-3 is less stable, with mean 84.865%.

## Flow-level result

The bounded flow-level result should not be treated as a final paper reproduction:

| Source | Target | DSC cross accuracy | Baseline cross accuracy |
|---|---|---:|---:|
| Unicauca | UTMobile | 50.000% | 50.000% |
| Unicauca | 5G | 89.431% | 89.431% |
| UTMobile | Unicauca | 0.700% | 0.700% |
| UTMobile | 5G | 13.821% | 13.821% |
| 5G | Unicauca | 100.000% | 100.000% |
| 5G | UTMobile | 50.000% | 50.000% |

These extreme values indicate cross-domain label/feature-semantic mismatch or insufficient harmonization and are not evidence of reliable generalization.

## Explanation consistency

Large-sample SHAP ranking has Spearman 0.700 across UTMobile and 5G. Top-1 Jaccard is 0.000 and top-3 Jaccard is 1.000. LIME ranking has Spearman 0.900 and top-1/top-2/top-3 Jaccard 1.000.

SHAP-vs-LIME agreement is Spearman 0.900 on UTMobile and 0.700 on 5G. These are bounded packet-feature results, not flow-level explanations.

UTMobile LIME coverage was 50 correct and only 14 incorrect samples, despite requesting 50 incorrect; 5G had 50 correct and 50 incorrect.

## Unicauca base-paper reproduction

The existing bounded flow experiment reports Unicauca Netflix/YouTube within-dataset accuracy of 100% for DSC and baseline. This is a two-class flow-subset result and is not comparable directly with the paper's reported 99.96% broad accuracy. The paper claim gap is 0.04 percentage points in nominal accuracy, but this result is not evidence of reproducing the paper because class set, preprocessing, features, and full dataset protocol differ.
