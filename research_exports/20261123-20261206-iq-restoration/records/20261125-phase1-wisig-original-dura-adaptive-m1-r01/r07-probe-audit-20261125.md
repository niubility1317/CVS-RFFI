# R07 probe audit, 2026-11-25

Run 20261125-phase1-wisig-original-dura-adaptive-m1-r01. Read-only source comparison against historical R07, 20261019-phase1-restoration-learned-action-source-s2026092701-r07. Only estimated epochs with completed markers were audited. Simulator operator and scene files were read exclusively by this independent diagnostic. The estimate builder, optimizer and test remained unchanged.

Each of epochs 1, 5 and 10 was checked on 8,192 sampled source rows. Both saved operators received the same two new complex white probes. Reported values are mean per-packet normalized squared output errors, normalized by the original operator response, with the original 1e-4 denominator floor. Across distorted packets, means were 4.839%, 4.947% and 4.823%; epoch 10 included 6,947 distorted packets, median 1.054%, P90 14.241%. The same operators applied to the paired source clean IQ had mean 2.008%, median 0.422%, P90 5.857%. The sampled clean rows had zero mismatch.

Epoch 10 scene probe means were low urban 11.735% (1,146), mid urban 7.914% (1,149), high urban 2.907% (1,143), low suburban 2.832% (1,127), mid 2.500% (1,152), high 1.273% (1,230).

Frequency validation used 4,096 randomly sampled distorted rows from sealed epoch 10. One probe excited the per-packet set of FFT bins covering at least 90% of clean IQ power, median 71/256 bins. The other excited the complementary bins. Both probes were normalized to the same expected input energy. Average errors were 2.611% and 5.615%. Low urban showed 6.518% and 13.307%, mid urban 4.292% and 9.283%. This diagnostic identifies where the operator mismatch is strongest. It does not isolate the share caused by the estimator fit versus the projection adapter.

At the matched epoch 7, the in-training probe losses with their own targets were 0.081095 and 0.081581. At epoch 10, they were 0.079399 and 0.042182. No trained estimate-supervised R07 E20 or WiSig R69 score was yet available at the audit. The self-target loss gap and the independent cross-target error are separate quantities.
