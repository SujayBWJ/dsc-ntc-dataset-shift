# Efficiency measurements

| Dataset/model | Parameters | FLOPs/sample | CPU ms/sample | Timing |
| --- | --- | --- | --- | --- |
| Unicauca / DSC-CNN | 29581 | 1042944 | 3.6266056000022218 | 1 CPU thread, 100 warmup + 1,000 timed forwards |
| Unicauca / Standard-conv baseline | 55597 | 3436416 | 1.906777800002601 | 1 CPU thread, 100 warmup + 1,000 timed forwards |
| UTMobileNet2021 / DSC-CNN | 11650 | 109952 | 2.6702060003299266 | 1 CPU thread, 5 warmup + 50 timed forwards |
| UTMobileNet2021 / Standard-conv baseline | 37666 | 370112 | 1.3218760001473129 | 1 CPU thread, 5 warmup + 50 timed forwards |
| 5G / DSC-CNN | 11650 | 109952 | 2.8422260005027056 | 1 CPU thread, 5 warmup + 50 timed forwards |
| 5G / Standard-conv baseline | 37666 | 370112 | 1.4401080005336553 | 1 CPU thread, 5 warmup + 50 timed forwards |

The baseline matches the DSC stem, branch structure, kernels, normalization, pooling, and classifier; its depthwise-separable convolutions are replaced by standard convolutions. Unicauca timing used 100 warmups and 1,000 timed forwards; packet model values use the existing runner's five warmups and 50 timed forwards. FLOPs are forward-hook estimates (Conv1d/Linear multiply-add counted as 2 operations; other operators are excluded).
