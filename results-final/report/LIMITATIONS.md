# Limitations

- Only the Netflix/YouTube overlap is evaluated across UTMobileNet2021 and 5G.
- Unicauca is not cross-comparable to packet-domain data (flow features vs packet features).
- All 5G Netflix samples originate from one capture file.
- Unicauca was capped at 200 sampled rows per `web_service` class; packet datasets were capped at 2,000 rows per class by the existing loader.
- Unicauca uses 3 seeds; packet cross-dataset experiments use 5 seeds. Prior seed-instability artifact used 10 seeds.
- All model training and CPU timing were run on a single CPU environment; no GPU result is claimed.
- The repository did not include a verified base-paper class list or full reproduction protocol; all 141 observed Unicauca `web_service` labels were used.
- Packet loader caps while traversing files; the sampled rows are not a group-aware or randomized file-level sample. This remains a sampling limitation.
