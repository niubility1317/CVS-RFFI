# Practical source-stable DURA prior and historical receiver screen

Run `20261202-phase1-lora-source-stable-metric-s2026121361-r01`, dataset `lora`, Git `69bcbf0cf78b6659fa9957ccaa2db63b74cb03e2`, seed `2026121361`.

## Source fit and candidate

Reuse the two fixed legal U IQ banks, using exactly 7680 LoRa Full native IQ packets in 5 receiver groups (1536 per group). See the [source pair extension record](project:/local_artifacts/20261202-phase1-lora-expanded-joint-action-s2026121341-r01/readback/expanded-source.json). Both use their existing same-packet Clean and two balanced Practical views. The metric uses source IQ only. Source V, TX, recognizer weights and outputs, pseudo-labels, target IQ, labels and target statistics all stay outside fit and metric estimation. Read the three IQ tensors via mmap. Selector and fit commit are fixed before new target access.

Compute deterministic native input spectral and lag statistics (the eight fixed W24 aperture windows, 560 dimensions). Estimate within-session Clean variation and uncentered covariance of the two same-packet Practical errors. Use 24 generalized covariance directions, nuisance ridge 0.05 and feature scale floor 0.05. Optimize robust projected signature error plus loss above the original anchor's source error (0.60), full signature anchoring (0.15), mild phase-aware stage waveform loss (0.05, 0.08, 0.16), positive precision loss (0.10) and Clean signature protection (0.20 in the Clean loss). Fit the metric once and use it during training only. The solver has three prior stages, two CG updates per stage, and positive mean-one 16-band received-domain precision. Retain original R02/R07. New prior blocks around the lawful frozen LoRa native real-gain anchor. Precision and low-severity detail start fresh. R69 serves as the matched evaluation comparator. Fixed final update: AdamW, batch 16, 2 epochs, 960 steps.

## Historical receiver and blind screen

RTL-4 lost 1.65 pp on Clean against real gain in the early combined route and 0.70 pp on mid urban in the 4800-step retrain. Use the existing 600 indices and seed 2026121201 from its fixed Clean diagnostic for Clean and practical_mid_urban. The population and panel have historical development exposure. All candidate and matched benchmark scores use exactly the same physical IDs and the frozen default classifier head (W24 E104). [Earlier formal result](../20261201-phase1-unified-inherited-routing-score-s2026120191-r01/report.md) and [4800-step formal result](../20261202-phase1-unified-r17-prior-4800-formal-s2026120581-r02/report.md).

Report same-packet repairs, harms, paired 95% interval, halves and TX groups. Fixed promotion threshold requires net at least +6 on the difficult view, each fixed half at least +2, and Clean net at least -1, against matched DURA and real gain. Report raw bypass and same-weight unit precision. Formal seven-scene readout follows this screen for each qualifying side.

## Execution

Windows checkout `n607-project:/dura-real-gain-fusion/CVS-RFFI-repo`, immutable N607 CWD `n607-project:/releases/20261202-phase1-lora-source-stable-metric-s2026121361-r01-release`, remote output `n607-project:/runs/20261202-phase1-lora-source-stable-metric-s2026121361-r01`, local outputs `project:/local_artifacts/20261202-phase1-lora-source-stable-metric-s2026121361-r01`. GPU highest free memory among 3,0,5,7,6 with at least 10240 MiB. Existing ordinary N607 runner and one worker per dataset. Run `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_source_stable_metric_run dispatch n607-project:/releases/20261202-phase1-lora-source-stable-metric-s2026121361-r01-release/runtime.json`. One real source no-query smoke, compile and release archive SHA comparison, and observed process/GPU/log progress.

Preserve unrelated tasks and existing artifacts. Stop the affected run for input, protocol, nonfinite or other systemic failure. Expected source metric, fitted weight, resource evidence, fixed receiver blind predictions and independent CPU truth after both matrices freeze.
