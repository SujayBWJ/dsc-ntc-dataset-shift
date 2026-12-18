# TASK 1 Audit

> **INVALID, SUPERSEDED:** The flow grid in this audit was produced by the old flow builder.
> It is not valid for the fixed 10-second-window phase1b analysis. Do not use its
> cross-dataset or within-dataset numbers as model conclusions.

## Shared label map

- netflix = 0
- youtube = 1
- YouTube Live = youtube

## Baseline and DSC

`LightweightDSCCNN` and `BaselineCNN` are different model classes.
`BaselineCNN` uses standard 3x3/5x5 convolutions with equivalent stage/channel depths;
`LightweightDSCCNN` uses depth-wise separable convolutions in its branches.

The six pairs matched 4 decimals in the earlier run because the Unicauca Netflix label
`NetFlix` was not matched and 5G flow parsing was incomplete. Those runs were superseded
by this corrected audit. In 5G-origin pairs, the corrected 5G flow distribution is only
13 Netflix and 110 YouTube flows, so the same-session 5G result is dominated by the
majority YouTube class and can make distinct model classes produce identical predictions.

## Sampling and grouping

- Sampling method: random without replacement
- Cap: 5,000 flows per class
- Unicauca actual: 2,068 Netflix flows and 5,000 YouTube flows
- UTMobile actual: 5,000 Netflix flows and 5,000 YouTube flows
- 5G actual: 13 Netflix flows and 110 YouTube flows
- 5G had 1 Netflix file and 6 YouTube/YouTube Live files
- 5G grouping: 5-tuple when ports are available; source/destination/protocol 3-tuple fallback
- 5G within-dataset result is marked **same-session, optimistic**

## Five-seed pair summary

| Source | Target | Model | Within accuracy mean +/- std | Target accuracy mean +/- std | Netflix target fraction mean +/- std |
|---|---|---|---:|---:|---:|
| Unicauca | Unicauca | DSC | 0.7711 +/- 0.0188 | 0.7724 +/- 0.0125 | 0.1527 +/- 0.0501 |
| Unicauca | Unicauca | BASELINE | 0.7717 +/- 0.0253 | 0.7758 +/- 0.0215 | 0.1491 +/- 0.0512 |
| Unicauca | UTMobileNet2021 | DSC | 0.7706 +/- 0.0183 | 0.4290 +/- 0.0645 | 0.0929 +/- 0.0912 |
| Unicauca | UTMobileNet2021 | BASELINE | 0.7717 +/- 0.0253 | 0.4210 +/- 0.0726 | 0.1092 +/- 0.1006 |
| Unicauca | 5G-Traffic | DSC | 0.7706 +/- 0.0183 | 0.8472 +/- 0.0396 | 0.0537 +/- 0.0522 |
| Unicauca | 5G-Traffic | BASELINE | 0.7717 +/- 0.0253 | 0.8374 +/- 0.0407 | 0.0634 +/- 0.0502 |
| UTMobileNet2021 | Unicauca | DSC | 0.6529 +/- 0.0301 | 0.2897 +/- 0.0017 | 0.9892 +/- 0.0060 |
| UTMobileNet2021 | Unicauca | BASELINE | 0.6395 +/- 0.0392 | 0.2915 +/- 0.0055 | 0.9875 +/- 0.0022 |
| UTMobileNet2021 | UTMobileNet2021 | DSC | 0.6528 +/- 0.0299 | 0.6564 +/- 0.0369 | 0.3408 +/- 0.0833 |
| UTMobileNet2021 | UTMobileNet2021 | BASELINE | 0.6395 +/- 0.0392 | 0.6402 +/- 0.0439 | 0.3219 +/- 0.1001 |
| UTMobileNet2021 | 5G-Traffic | DSC | 0.6528 +/- 0.0299 | 0.1805 +/- 0.0646 | 0.9252 +/- 0.0646 |
| UTMobileNet2021 | 5G-Traffic | BASELINE | 0.6395 +/- 0.0392 | 0.2569 +/- 0.2254 | 0.8358 +/- 0.2544 |
| 5G-Traffic | Unicauca | DSC | 0.8800 +/- 0.0000 | 0.7074 +/- 0.0000 | 0.0000 +/- 0.0000 |
| 5G-Traffic | Unicauca | BASELINE | 0.8800 +/- 0.0000 | 0.7074 +/- 0.0000 | 0.0000 +/- 0.0000 |
| 5G-Traffic | UTMobileNet2021 | DSC | 0.8800 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.0000 +/- 0.0000 |
| 5G-Traffic | UTMobileNet2021 | BASELINE | 0.8800 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.0000 +/- 0.0000 |
| 5G-Traffic | 5G-Traffic | DSC | 0.8800 +/- 0.0000 | 0.8943 +/- 0.0000 | 0.0000 +/- 0.0000 |
| 5G-Traffic | 5G-Traffic | BASELINE | 0.8800 +/- 0.0000 | 0.8943 +/- 0.0000 | 0.0000 +/- 0.0000 |

## Per-seed target values

| Pair | Model | Seed: target accuracy / Netflix fraction |
|---|---|---|
| Unicauca -> Unicauca | DSC | 0:0.7718/0.1464 | 1:0.7629/0.2349 | 2:0.7920/0.1570 | 3:0.7605/0.1094 | 4:0.7750/0.1157 |
| Unicauca -> Unicauca | BASELINE | 0:0.7841/0.1848 | 1:0.7646/0.2035 | 2:0.8070/0.1627 | 3:0.7497/0.0782 | 4:0.7735/0.1164 |
| Unicauca -> UTMobileNet2021 | DSC | 0:0.4980/0.0020 | 1:0.3578/0.1970 | 2:0.3752/0.1762 | 3:0.4913/0.0087 | 4:0.4227/0.0807 |
| Unicauca -> UTMobileNet2021 | BASELINE | 0:0.3592/0.1998 | 1:0.3633/0.1849 | 2:0.3826/0.1612 | 3:0.5000/0.0000 | 4:0.5000/0.0000 |
| Unicauca -> 5G-Traffic | DSC | 0:0.8943/0.0000 | 1:0.7886/0.1382 | 2:0.8455/0.0488 | 3:0.8699/0.0244 | 4:0.8374/0.0569 |
| Unicauca -> 5G-Traffic | BASELINE | 0:0.8618/0.0325 | 1:0.7967/0.1301 | 2:0.8049/0.0894 | 3:0.8943/0.0000 | 4:0.8293/0.0650 |
| UTMobileNet2021 -> Unicauca | DSC | 0:0.2927/0.9999 | 1:0.2889/0.9864 | 2:0.2892/0.9867 | 3:0.2890/0.9866 | 4:0.2888/0.9863 |
| UTMobileNet2021 -> Unicauca | BASELINE | 0:0.3012/0.9914 | 1:0.2890/0.9866 | 2:0.2889/0.9864 | 3:0.2893/0.9868 | 4:0.2888/0.9863 |
| UTMobileNet2021 -> UTMobileNet2021 | DSC | 0:0.7205/0.4643 | 1:0.6426/0.2974 | 2:0.6460/0.3550 | 3:0.6477/0.3483 | 4:0.6253/0.2391 |
| UTMobileNet2021 -> UTMobileNet2021 | BASELINE | 0:0.7123/0.4325 | 1:0.6408/0.2684 | 2:0.6293/0.2471 | 3:0.5938/0.4290 | 4:0.6249/0.2327 |
| UTMobileNet2021 -> 5G-Traffic | DSC | 0:0.2846/0.8211 | 1:0.1382/0.9675 | 2:0.1382/0.9675 | 3:0.1382/0.9675 | 4:0.2033/0.9024 |
| UTMobileNet2021 -> 5G-Traffic | BASELINE | 0:0.6585/0.3821 | 1:0.1382/0.9675 | 2:0.1626/0.9431 | 3:0.1382/0.9675 | 4:0.1870/0.9187 |
| 5G-Traffic -> Unicauca | DSC | 0:0.7074/0.0000 | 1:0.7074/0.0000 | 2:0.7074/0.0000 | 3:0.7074/0.0000 | 4:0.7074/0.0000 |
| 5G-Traffic -> Unicauca | BASELINE | 0:0.7074/0.0000 | 1:0.7074/0.0000 | 2:0.7074/0.0000 | 3:0.7074/0.0000 | 4:0.7074/0.0000 |
| 5G-Traffic -> UTMobileNet2021 | DSC | 0:0.5000/0.0000 | 1:0.5000/0.0000 | 2:0.5000/0.0000 | 3:0.5000/0.0000 | 4:0.5000/0.0000 |
| 5G-Traffic -> UTMobileNet2021 | BASELINE | 0:0.5000/0.0000 | 1:0.5000/0.0000 | 2:0.5000/0.0000 | 3:0.5000/0.0000 | 4:0.5000/0.0000 |
| 5G-Traffic -> 5G-Traffic | DSC | 0:0.8943/0.0000 | 1:0.8943/0.0000 | 2:0.8943/0.0000 | 3:0.8943/0.0000 | 4:0.8943/0.0000 |
| 5G-Traffic -> 5G-Traffic | BASELINE | 0:0.8943/0.0000 | 1:0.8943/0.0000 | 2:0.8943/0.0000 | 3:0.8943/0.0000 | 4:0.8943/0.0000 |

## Flows, files/sessions, and replacement

| Dataset | Netflix flows | YouTube flows | Netflix files/sessions | YouTube files/sessions | Replacement used |
|---|---:|---:|---:|---:|---|
| Unicauca | 2,068 | 5,000 | 1 | 1 | No |
| UTMobileNet2021 | 5,000 | 5,000 | 298 | 258 | No |
| 5G-Traffic | 13 | 110 | 1 | 6 | No |

Unicauca has only 2,068 Netflix flows. The 5,000 cap was not enforced by
replacement; 2068 Netflix flows were all available and used.

## Confusion matrices

The full 5-seed confusion matrices are stored in
`results-final/phase1/audit.json` under each pair and seed.

Seed 0 matrices:

- Unicauca -> Unicauca
  - DSC target: [[745, 1323], [290, 4710]]; within: [[161, 253], [53, 947]]
  - BASELINE target: [[924, 1144], [382, 4618]]; within: [[196, 218], [69, 931]]
- Unicauca -> UTMobileNet2021
  - DSC target: [[0, 5000], [20, 4980]]; within: [[133, 281], [29, 971]]
  - BASELINE target: [[295, 4705], [1703, 3297]]; within: [[196, 218], [69, 931]]
- Unicauca -> 5G-Traffic
  - DSC target: [[0, 13], [0, 110]]; within: [[133, 281], [29, 971]]
  - BASELINE target: [[0, 13], [4, 106]]; within: [[196, 218], [69, 931]]
- UTMobileNet2021 -> Unicauca
  - DSC target: [[2068, 0], [4999, 1]]; within: [[660, 340], [248, 752]]
  - BASELINE target: [[2068, 0], [4939, 61]]; within: [[621, 379], [218, 782]]
- UTMobileNet2021 -> UTMobileNet2021
  - DSC target: [[3424, 1576], [1219, 3781]]; within: [[654, 346], [243, 757]]
  - BASELINE target: [[3224, 1776], [1101, 3899]]; within: [[621, 379], [218, 782]]
- UTMobileNet2021 -> 5G-Traffic
  - DSC target: [[13, 0], [88, 22]]; within: [[654, 346], [243, 757]]
  - BASELINE target: [[9, 4], [38, 72]]; within: [[621, 379], [218, 782]]
- 5G-Traffic -> Unicauca
  - DSC target: [[0, 2068], [0, 5000]]; within: [[0, 3], [0, 22]]
  - BASELINE target: [[0, 2068], [0, 5000]]; within: [[0, 3], [0, 22]]
- 5G-Traffic -> UTMobileNet2021
  - DSC target: [[0, 5000], [0, 5000]]; within: [[0, 3], [0, 22]]
  - BASELINE target: [[0, 5000], [0, 5000]]; within: [[0, 3], [0, 22]]
- 5G-Traffic -> 5G-Traffic
  - DSC target: [[0, 13], [0, 110]]; within: [[0, 3], [0, 22]]
  - BASELINE target: [[0, 13], [0, 110]]; within: [[0, 3], [0, 22]]

## UTMobile -> Unicauca diagnosis

The corrected UTMobile -> Unicauca target accuracy is 28.9728% mean for DSC
and 29.1454% mean for baseline, not 0.70%. The earlier 0.70% was produced
from a bugged Unicauca flow set with no Netflix flows. **Bug fixed**.

The UTMobile flow parser has a direction/unit convention that differs from
Unicauca: UTMobile duration/inter-arrival features are near zero because the
bounded parser groups packets in 5-tuple/session slices; it reports frame.len
values rather than Unicauca's directional flow byte totals.

### Per-feature KS and single-feature Unicauca accuracy

| Feature | UT -> Uni KS | 5G -> Uni KS | UT single-feature Uni accuracy | 5G single-feature Uni accuracy |
|---|---:|---:|---:|---:|
| duration | 0.9895 | 0.2711 | 0.2926 | 0.6907 |
| packet_count | 0.2602 | 0.2517 | 0.5618 | 0.7060 |
| byte_count | 0.2236 | 0.2120 | 0.6812 | 0.7057 |
| forward_packet_count | 0.2873 | 0.2970 | 0.5785 | 0.7068 |
| reverse_packet_count | 0.9751 | 0.9751 | 0.2926 | 0.7074 |
| forward_byte_count | 0.3038 | 0.3337 | 0.7098 | 0.7078 |
| reverse_byte_count | 0.9751 | 0.9751 | 0.2926 | 0.7074 |
| packet_length_mean | 0.1845 | 0.1668 | 0.7074 | 0.7074 |
| packet_length_std | 0.3868 | 0.3988 | 0.7074 | 0.7074 |
| packet_length_min | 0.7802 | 0.3276 | 0.7074 | 0.7074 |
| packet_length_max | 0.5234 | 0.4940 | 0.7074 | 0.7074 |
| inter_arrival_mean | 0.9895 | 0.2638 | 0.2926 | 0.7074 |
| inter_arrival_std | 0.6669 | 0.2659 | 0.2926 | 0.7077 |
| inter_arrival_min | 0.9769 | 0.5587 | 0.2926 | 0.7074 |
| inter_arrival_max | 0.9895 | 0.2468 | 0.2926 | 0.6549 |

## 5G -> Unicauca diagnosis

The corrected 5G -> Unicauca target accuracy is 70.7414% mean for both
models, not 100%. The earlier 100% came from the bugged Unicauca flow set
that omitted Netflix flows. **Bug fixed**.

Both corrected models predict almost entirely YouTube; Unicauca has 70.75%
YouTube flows, so 70.74% target accuracy is consistent with predicting the
majority class rather than true generalization.

## Direction, byte, and unit conventions

- UTMobile: frame.time used for UTC timestamps; frame.len for packet bytes;
  direction is inferred only from source/destination 5-tuple grouping.
- 5G: packet Time and Length; source/destination/protocol 3-tuple fallback
  because the extracted CSVs do not expose the required TCP/UDP ports.
- Unicauca: flowDuration seconds, octet and packet counts, packet-size bytes,
  directional counts, and forward/reverse IAT seconds.

## Suspicious-result labels

- Bugged Unicauca `NetFlix` label mapping: **bug fixed**
- Old UTMobile -> Unicauca 0.70%: **bug fixed**
- Old 5G -> Unicauca 100%: **bug fixed**
- UTMobile and 5G cross-target class collapse: **real dataset artifact**
- Exact 5G-origin DSC/baseline equality after the label fix: **real dataset artifact**
- Remaining packet-to-flow feature mismatch where UTMobile duration/IAT is zero:
  **unexplained** pending a flow builder fix.

## Full machine-readable result

- [audit.json](audit.json)

## TASK 1c feature comparability

The old phase-1 flow grid remains invalid and superseded.

- Flow definition: Unicauca uses the whole provided flow. UTMobile and 5G use
  10-second windows keyed by 5-tuple; 5G uses source/destination/protocol because
  source and destination ports are not available. Minimum 5 packets per flow.
- Direction: UTMobile and 5G have source/destination IP columns. The canonical
  direction rule is `min(IP)` to `max(IP)` for forward and reverse in the opposite
  direction. Forward/reverse features are dropped from the common set.
- Constant/directional features: dropped from comparability.
- UTMobile: 120 sampled files, 59 Netflix file groups and 60 YouTube file groups;
  1,654 Netflix flows and 2,347 YouTube flows after minimum 5 packets.
- 5G: 33,836 YouTube flows and 11,944 Netflix flows; all 5G Netflix flows come
  from one capture file (`Netflix_1.csv`), and YouTube comes from six files.
- Unicauca: 2,068 Netflix and 5,000 YouTube flows; 5,000 YouTube cap random,
  no replacement.
- UTMobile packet lengths: 119 of 120 sampled files were in range and had the
  standard layout. One file was excluded for `frame.len` values of 2,147,483,647:
  `netflix_browse-home_2019-03-17_09-27-47_5bd0c615.csv`.
- Header layouts: the 120-file UTMobile sample has `frame.time`, `frame.len`,
  `frame.number`, `ip.src`, `ip.dst`, and protocol/port columns in the standard
  layout; the excluded file is otherwise in the same layout but has sentinel
  packet lengths.
- Earlier packet-level seed instability: NO, it used the ZIP dataset paths and
  did not enumerate/read these exact extracted sampled file paths.
- 5G protocol raw column: `Protocol`. TCP/UDP mapping is reliable for those
  values, but GQUIC/QUIC and many dissection labels prevent a reliable shared
  protocol code. Protocol is dropped.

Class ordering flips were found in all five candidate intensive features:

- `packet_length_mean`
- `packet_length_std`
- `inter_arrival_mean`
- `packets_per_second`
- `bytes_per_second`

Therefore no comparable intensive common feature remains. The exact decision is:

**Unicauca is not cross-comparable**

Plan B:

- Unicauca is used for within-dataset reproduction only, with the full feature set
  and all classes.
- Cross-dataset experiments are limited to UTMobileNet2021 ↔ 5G on the shared
  window feature set.
