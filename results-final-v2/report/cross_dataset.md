# UTMobileNet2021 ↔ 5G packet-level results

| Pair | Model | Accuracy mean | Accuracy std | Balanced accuracy mean | Balanced accuracy std | Macro F1 mean | Macro F1 std | Predicted Netflix fraction mean | Predicted Netflix fraction std | Accuracy min | Accuracy max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| utmobilenet2021_to_5g_traffic | DSC-CNN | 0.9596500000000001 | 0.008988882021697706 | 0.9596500000000001 | 0.008988882021697722 | 0.9596261460430547 | 0.00897552179764657 | 0.47645 | 0.011358366960087189 | 0.94375 | 0.965 |
| utmobilenet2021_to_5g_traffic | Baseline | 0.7988999999999999 | 0.2224359177381207 | 0.7988999999999999 | 0.2224359177381207 | 0.7585877497950883 | 0.27759995625670897 | 0.657 | 0.24901204790130133 | 0.55525 | 0.96475 |
| 5g_traffic_to_utmobilenet2021 | DSC-CNN | 0.6444500000000001 | 0.026246666454999564 | 0.6444500000000001 | 0.026246666454999564 | 0.592046242995079 | 0.04045175475009968 | 0.85545 | 0.026303754484863925 | 0.5975 | 0.6565 |
| 5g_traffic_to_utmobilenet2021 | Baseline | 0.6569 | 0.002295375786227601 | 0.6569 | 0.002295375786227601 | 0.611174260201824 | 0.0034157662466869853 | 0.8429 | 0.0027420339166392485 | 0.65575 | 0.661 |

Seed-instability note: in this five-seed run, UTMobileNet2021→5G baseline accuracy ranged from 55.53% to 96.47%. The earlier 10-seed all-feature analysis is a separate experiment and is not pooled with this packet-feature run.
