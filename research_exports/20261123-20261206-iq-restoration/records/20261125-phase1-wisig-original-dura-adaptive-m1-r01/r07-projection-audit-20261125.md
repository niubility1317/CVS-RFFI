# R07 projection audit

Experiment 20261125-phase1-wisig-original-dura-adaptive-m1-r01. The sample was drawn uniformly from sealed source epoch 10, 1,536 row positions (seed 155782), 1,310 non-identity observations. Adaptive was recomputed on paired IQ alone using the released settings. Archived simulator action and scene data were opened only after Adaptive finished to produce the reference waveform and group the comparisons. No training targets or checkpoints were changed. The same outputs were obtained by the confirmed calculation using independent worker processes.

Per-packet normalized squared waveform errors on the actual source clean IQ, averaged over the distorted sample. The denominator is historical native output power with a 1e-4 floor. The middle column uses the difference between the post-projection and pre-projection estimated waveforms with the same normalization. The other two columns compare to the historical reference waveform.

| Scene | n | Pre-projection vs reference | Projection difference | Post-projection vs reference | Cross term |
| --- | ---: | ---: | ---: | ---: | ---: |
| All distorted | 1310 | 0.006590 | 0.016111 | 0.019417 | -0.003284 |
| Practical low urban | 229 | 0.022342 | 0.032331 | 0.044534 | -0.010140 |
| Practical mid urban | 215 | 0.009131 | 0.028486 | 0.033332 | -0.004285 |
| Practical high | 215 | 0.000221 | 0.005498 | 0.005549 | -0.000171 |

Training log matched epochs 7 to 11. Estimated target probe loss 0.081095 to 0.076560 (-5.59%), original 0.081581 to 0.038688 (-52.58%). At estimated epoch 11 the weighted log-variance contribution was 0.004622, about 5.7% of 0.081182 total loss. This is a loss-value decomposition, not a gradient analysis. Both schedules had epoch 11 last LR 0.0001025963. The waveform measurement measures the adapter effect on the fitted waveform; it does not decompose broadband probe error or explain by itself why a training floor arises.
