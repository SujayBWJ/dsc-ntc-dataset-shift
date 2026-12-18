# Limitations

- The seed test is bounded to 2,000 source and 2,000 target rows per class and 10 epochs.
- The current seed test sampling method has not yet implemented randomized reservoir sampling across every UTMobile/5G file. The JSON explicitly records this.
- The flow experiment is a feasible bounded implementation of packet-to-flow aggregation. UTMobile and 5G files are grouped by source file/session and five-tuple fields where available.
- 5G packet timestamps and UTMobile packet timestamps may have different semantics and parsing precision.
- Unicauca Netflix/YouTube results do not reproduce the entire base-paper model, preprocessing, all classes, or 99.96% claim.
- The SHAP/LIME run uses the available 5-feature packet representation and should not be extrapolated to the paper's full model input.
- FLOPs are forward-hook estimates and are not hardware-profiler measurements.
