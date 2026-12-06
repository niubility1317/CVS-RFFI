# R07 E20 common-reference probe audit

2026-11-25, N607 run 20261125-phase1-wisig-original-dura-adaptive-m1-r01. Compared the two frozen E20/4940 R07 checkpoints. Verified the coarse networks are bitwise identical. Evaluated 128 randomly drawn source V physical rows (seed 271397), repeated over clean and six Practical source observations, using two shared complex white probes (seed 20261125). The common reference was the archived native R07 validation operator. The audit was CPU-only, read no target IQ or labels and made no training changes.

| Source validation view | Original R07 probe NMSE | Estimated-supervision R07 probe NMSE |
| --- | ---: | ---: |
| Clean | 0.00996% | 0.01981% |
| High | 0.58730% | 1.32829% |
| High Urban | 0.94749% | 2.45361% |
| Low Suburban | 0.92582% | 2.46436% |
| Low Urban | 4.82187% | 13.51600% |
| Mid | 0.77698% | 1.49152% |
| Mid Urban | 4.33709% | 10.52822% |
| Six Practical average | 2.06609% | 5.29700% |

Mean log-variance squared errors across the six practical views were 0.05319 and 0.05974. These measurements quantify the learned R07 operators on source V. They are independent of the in-training own-target losses and do not measure final R69 or PAMF accuracy.
