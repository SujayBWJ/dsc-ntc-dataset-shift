# Unicauca vs base paper

| Model | Accuracy mean | Accuracy std | Macro precision mean | Macro precision std | Macro recall mean | Macro recall std | Macro F1 mean | Macro F1 std | Parameters | FLOPs/sample | CPU ms/sample |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DSC-CNN | 0.12825681591817767 | 0.01643952344960121 | 0.055953741544838224 | 0.0064642743455451575 | 0.09744877717709145 | 0.001997365787420169 | 0.04646575686124374 | 0.0037615870332615674 | 29581 | 1042944 | 3.852912300004391 |
| Standard-conv baseline | 0.14939137457666174 | 0.010569421131724797 | 0.056223388767573323 | 0.011670195093418403 | 0.11173668842177766 | 0.005986725507128234 | 0.05891533540817012 | 0.009397407164808236 | 55597 | 3436416 | 2.2480426999973133 |
| Base paper reference | 0.9996 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 30611 | 627000 | n/a |

Gap note (five lines):
- The paper reports 99.96% accuracy, 30,611 parameters, and 627,000 FLOPs.
- This run measured 141 Unicauca `web_service` classes and 46 transformed input features.
- DSC accuracy was 12.83% ± 1.64%; baseline accuracy was 14.94% ± 1.06%.
- The DSC model has 29,581 parameters and 1,042,944 estimated FLOPs/sample.
- The repository did not contain a verified paper class list or full protocol; this is not an exact reproduction.
