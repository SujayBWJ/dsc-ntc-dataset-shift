# Unicauca vs base paper

| Model | Accuracy mean | Accuracy std | Macro precision mean | Macro precision std | Macro recall mean | Macro recall std | Macro F1 mean | Macro F1 std | Parameters | FLOPs/sample | CPU ms/sample |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DSC-CNN | 0.12825681591817767 | 0.01643952344960121 | 0.06325871052799668 | 0.0069475087651411326 | 0.1102101727177607 | 0.0011343219442469694 | 0.05252446068026415 | 0.003645519619622859 | 29581 | 1042944 | 3.6266056000022218 |
| Standard-conv baseline | 0.14939137457666174 | 0.010569421131724797 | 0.06348951792236814 | 0.01368408414940327 | 0.12607520795891985 | 0.007661414480342517 | 0.06651169439968407 | 0.011129061776896185 | 55597 | 3436416 | 1.906777800002601 |
| Base paper reference | 0.9996 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 30611 | 627000 | n/a |

Gap note (five lines):
- The paper reports 99.96% accuracy, 30,611 parameters, and 627,000 FLOPs.
- This run measured 141 Unicauca `web_service` classes and 46 transformed input features.
- DSC accuracy was 12.83% ± 1.64%; baseline accuracy was 14.94% ± 1.06%.
- The DSC model has 29,581 parameters and 1,042,944 estimated FLOPs/sample.
- The repository did not contain a verified paper class list or full protocol; this is not an exact reproduction.
