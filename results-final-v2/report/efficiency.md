# Efficiency measurements

| Dataset/model | Parameters | FLOPs/sample | CPU ms/sample | Timing |
| --- | --- | --- | --- | --- |
| Unicauca / DSC-CNN | 29581 | 1042944 | 3.852912300004391 | 1 CPU thread, 100 warmup + 1,000 timed forwards |
| Unicauca / Standard-conv baseline | 55597 | 3436416 | 2.2480426999973133 | 1 CPU thread, 100 warmup + 1,000 timed forwards |
| UTMobileNet2021 / DSC-CNN | 11650 | 109952 | 3.7062639999203384 | 1 CPU thread, 5 warmup + 50 timed forwards |
| UTMobileNet2021 / Standard-conv baseline | 37666 | 370112 | 1.8251700000837445 | 1 CPU thread, 5 warmup + 50 timed forwards |
| 5G / DSC-CNN | 11650 | 109952 | 3.709596000262536 | 1 CPU thread, 5 warmup + 50 timed forwards |
| 5G / Standard-conv baseline | 37666 | 370112 | 1.6427200002362952 | 1 CPU thread, 5 warmup + 50 timed forwards |

The baseline matches the DSC stem, branch structure, kernels, normalization, pooling, and classifier; its depthwise-separable convolutions are replaced by standard convolutions. Unicauca timing used 100 warmups and 1,000 timed forwards; packet model values use the existing runner's five warmups and 50 timed forwards. FLOPs are forward-hook estimates implemented in the project (Conv1d/Linear multiply-add counted as 2 operations, i.e. 1 MAC = 2 FLOPs; other operators are excluded). FLOPs differ from the paper's 0.627M because this run uses 46 transformed input features and 141 observed classes rather than the paper's reported experimental setup, and the counting convention/tool coverage may differ. The measurements show DSC has fewer estimated FLOPs but higher CPU latency in all measured model pairs; that is consistent with depthwise convolutions being memory-bound, but no hardware profiler was run, so the cause is not directly established.
