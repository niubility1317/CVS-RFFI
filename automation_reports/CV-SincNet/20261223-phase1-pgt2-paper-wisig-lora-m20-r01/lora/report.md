# lora PGT2 full paired evaluation

Fixed exposed benchmark. Mean and sample SD across three reader seeds.
Descriptive intervals resample complete receivers. Gains are percentage points.
Compute time is measured under shared GPU load. The first cost row measures the deployed model.

| Population | Output | Clean % | Six % | Six macro-F1 % | U-L % |
|---|---|---:|---:|---:|---:|
| cross_rx | Raw | 94.504 ± 0.122 | 71.475 ± 0.201 | 71.431 ± 0.218 | 46.250 ± 0.033 |
| cross_rx | BAG42 | 95.220 ± 0.492 | 77.706 ± 0.565 | 77.679 ± 0.564 | 54.942 ± 0.840 |
| cross_rx | PGT2 | 95.032 ± 0.502 | 77.658 ± 0.640 | 77.647 ± 0.642 | 54.724 ± 0.998 |

| Primary six-condition comparison | Change | Receiver interval |
|---|---:|---:|
| PGT2 − Raw | +6.1833 | [5.6646, 6.7022] |
| BAG42 − Raw | +6.2307 | [5.7295, 6.7415] |
| PGT2 − BAG42 | -0.0474 | [-0.1154, 0.0233] |
