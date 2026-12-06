# R07 operator conversion source pilot

Current run 20261125-phase1-wisig-original-dura-adaptive-m1-r01. The release and its training job were not edited. Candidate code and two raw result files are under the matching local_artifacts directory.

The pilot retains the original full-packet Adaptive candidate bank, selection penalty 4 and coefficients. Selected input lags, conjugate paths, derivatives and time modulation are converted into a time-by-lag linear and conjugate operator. Fast rank-one factorization maps those coefficients to the original 64-tap, shared-kernel, time-varying main/image schema. Representability is limited to causal lags 0 through 63; out-of-schema lags are omitted. No simulator action, simulator variance, target data or F reads occur during candidate estimation. Existing simulator actions are opened after all candidates finish, exclusively for comparison. This pilot evaluates action conversion only.

Source epoch 11 used 1,536 sampled physical positions and 1,276 distorted observations. Source epoch 13 used 3,072 positions disjoint from the first sample, producing 2,608 distorted observations and zero all-zero candidate operators. Both trials evaluated the same two complex white probes for both candidate and current conversion, with the original normalization. On epoch 11 the mean probe error was 4.2747% vs 2.4938%, and paired IQ 1.7521% vs 0.6087%.

| Source epoch 13 metric | Current projection | Operator projection |
| --- | ---: | ---: |
| Mean probe error, all six Practical | 5.0326% | 2.3063% |
| P90 probe error, all six Practical | 14.2572% | 6.6279% |
| Mean paired IQ error, all six Practical | 1.9563% | 0.6367% |
| Low Urban mean probe | 12.8887% | 6.3507% |
| Mid Urban mean probe | 8.2430% | 4.5670% |

Mean and P90 probe error fell in every one of the six Practical scenes in the second sample. The source pilot uses the original R07 Residual source observations and does not measure strong Full or WiSig PAMF accuracy. Live R07 through epoch 13 of the existing candidate shows 0.049003 action training error, improved from 0.076560 at epoch 11. The temporary prototype provides estimation evidence, not a second DURA release.
