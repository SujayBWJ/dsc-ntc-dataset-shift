# Network Traffic Classification under Dataset Shift

The final pipeline compares a DSC-CNN with a standard-convolution baseline on Unicauca and runs bidirectional packet-level transfer between UTMobileNet2021 and 5G. Dataset paths are read from `config.yaml`; data are not included in this repository. New outputs and checkpoints are written under `results-final-v2/`.

## Dataset paths

The paths in `config.yaml` must point to the extracted datasets:

- **Unicauca:** `E:\mini project\Dataset\Unicauca dataset\Unicauca-dataset-April-June-2019-Network-flows.csv`. The loader expects that CSV and columns including `flow_key` and `web_service`.
- **UTMobileNet2021:** `E:\mini project\Dataset\UTMobileNet2021\UTMobileNet2021\`. The loader recursively scans CSVs and uses filenames beginning `netflix_` or `youtube_`; each capture is expected to contain packet fields such as `frame.time` and `frame.len`.
- **5G:** `E:\mini project\Dataset\5G_Traffic_Datasets\`. The loader recursively scans CSVs beneath this directory and maps leaf capture folders named `Netflix`, `YouTube`, or `YouTube_Live`; YouTube Live maps to YouTube.

The repository's `config.yaml` currently contains machine-specific paths. Update those three paths on another machine; the CSV names and label-bearing folder/filename conventions above are what the loaders use.

## Run

```powershell
pip install -r requirements.txt
python run_all.py --quick
streamlit run app.py
```
