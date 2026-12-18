# Final experiment outputs

Generated from the extracted datasets configured in `config.yaml`. Values in the report tables are from the current final-push runs unless the path is explicitly listed under prior analyses.

## A. Unicauca within-dataset reproduction

- Results and settings: [report/unicauca/evaluation.json](report/unicauca/evaluation.json)
- Paper comparison: [report/unicauca_vs_paper.csv](report/unicauca_vs_paper.csv), [report/unicauca_vs_paper.md](report/unicauca_vs_paper.md)
- Model checkpoints, train-only transformers, and held-out sample arrays: `report/unicauca/{dsc,baseline}/seed_{0,1,2}/`
- All observed Unicauca `web_service` labels were included; sampling cap was 200 rows per label and splits were grouped by `flow_key`.

## B. UTMobileNet2021 ↔ 5G packet-level transfer

- Five-seed metrics, sampling counts, feature names, and per-seed results: [report/cross_dataset/evaluation.json](report/cross_dataset/evaluation.json)
- Human-readable results: [report/cross_dataset.csv](report/cross_dataset.csv), [report/cross_dataset.md](report/cross_dataset.md)
- Saved checkpoints, transformers, and app sample arrays: `report/cross_dataset/{utmobilenet2021_to_5g_traffic,5g_traffic_to_utmobilenet2021}/{dsc,baseline}/seed_{0,1,2,3,4}/`
- Each class was capped at 2,000 packet rows by the existing loader. The 5G Netflix class comes from one capture file.

## C. Dashboard

- App: [../app.py](../app.py)
- Six saved model/data combinations are checked in `tests/test_app_artifacts.py`.

## D. Report deliverables

- Efficiency: [report/efficiency.csv](report/efficiency.csv), [report/efficiency.md](report/efficiency.md)
- Limitations: [report/LIMITATIONS.md](report/LIMITATIONS.md)
- Figures (300 dpi): [report/cross_accuracy_per_seed.png](report/cross_accuracy_per_seed.png), [report/efficiency_bars.png](report/efficiency_bars.png), [report/shap_importance_across_domains.png](report/shap_importance_across_domains.png), [report/utmobile_vs_5g_comparison.png](report/utmobile_vs_5g_comparison.png)
- SHAP attribution data: [report/shap_importance.csv](report/shap_importance.csv) (GradientExplainer, 10 held-out samples per dataset, DSC-CNN).

## Prior phase artifacts

- Plan B decision: [phase1c/decision.md](phase1c/decision.md)
- Earlier 10-seed instability artifact: [seed_instability/seed_instability.json](seed_instability/seed_instability.json)
- Historical builder and audit results remain under `phase0/`, `phase1/`, `phase1b/`, and `phase1c/`; they are not substituted for the current model results.

## Reproduction entry point

The project README contains exactly three run commands: dependency installation, `python run_all.py --quick`, and `streamlit run app.py`.
