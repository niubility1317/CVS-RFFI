# Joint real-gain coarse input and DURA action

Run `20261202-phase1-wisig-joint-front-s2026121389-r01`, dataset `wisig`, commit `b306aeeacb2c0b3f9826bf26e3337f9afdbd02d9`, seed `2026121389`.

## Method and source

Compute the original fixed three-stage WiSig R17 posterior from the same received packet. Fit a copy of original R02. Apply a 16-band nonnegative real gain bounded by 0.60 to the complex R02-minus-anchor spectrum, then add the limited correction to the anchor. Use the entire 256-point window. Feed this coarse wave to a trainable copy of R07 and to each of two prior stages. Estimate one scalar noise variance and use two CG updates per stage. Initialize from the last two source-qualified R17 priors. Limit edits to 0.30 of anchor energy norm. The original frozen anchor is returned exactly when original severity is no higher than the most conservative group 99.5% clean source quantile. Same-weight ablation zeroes the actual coarse gain before R07.

Reuse 12,960 legal source U waveforms grouped by 15 WiSig receiver/date groups with same-packet Clean and two existing Practical observations from the paired-IQ bank. Cache frozen anchors before fitting. Minimize phase-aware paired stage losses and regret against the source anchor, jointly supervising R02 coarse IQ, R07 source clean projection and scalar noise. Source U provides IQ only. No transmitter labels, pseudo-labels, recognizer weights or outputs, source V, or target samples/statistics enter fitting. Original R69 remains the matched evaluation reference. Fixed AdamW schedule is batch 96, 6 epochs, 810 updates (front LR 0.00005, priors 0.0003, gain 0.0007). Use the last update.

## Fixed priority receiver readout

14-7 (blind index-2), original seed 2026121051, clean and practical_low_suburban. Reuse 600 registered physical packets and the independent truth-last score with Tri-SIG-TIME SSL F0 default head. These are historically exposed formal-test subsets. Apply exactly the previous requirement of at least +6 hard-view net (each fixed half +2 or more) and at most 1 lost Clean packet against each matching DURA and real-gain control and the original R17 before expanding. Compare raw, the original anchor, and same-weight no-coarse-gain predictions with paired intervals and the supported TX/date groups. Freeze both matrices before truth access. [Historical receiver rationale](../20261202-phase1-wisig-source-stable-metric-s2026121369-r01/report.md).

## N607 execution

Ordinary account and immutable CWD `n607-project:/releases/20261202-phase1-wisig-joint-front-s2026121389-r01-release`, output `n607-project:/runs/20261202-phase1-wisig-joint-front-s2026121389-r01`, local artifact root `project:/local_artifacts/20261202-phase1-wisig-joint-front-s2026121389-r01`. GPU 1 with at least 6144 MiB. Launch `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_joint_front_run dispatch n607-project:/releases/20261202-phase1-wisig-joint-front-s2026121389-r01-release/runtime.json`. One release SHA comparison and remote compile, real source no-query smoke, then PID/CWD/argv/GPU/log-growth check. Stop the affected run only on a systemic protocol, input, numerical or resource failure. Keep prior and other-run artifacts. Expected frozen weights, fit and timings, fixed panel, prediction arrays and independent CPU score.
