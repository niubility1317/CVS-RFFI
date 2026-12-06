# Exact source V replay added-noise counterfactual

- run_id：`20261206-diagnostic-exact-source-v-noise-lora-wisig-s2026120541-r100`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Recreate each registered frozen source V observation exactly and isolate its simulated additive noise. Compare direct simulated noiseless waveform, and known simulated noise substituted into both steps of frozen R92 local025 and R98 teacher025. Diagnosis only, no training or target.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## Preregistered source-only comparison

Three registered source V views and 600 same-side packets per view. This probes whether replacing only the simulator-added noise explains the gap to frozen strong controls on precisely the evaluation input. LoRa replays its historical context and aligned aperture; WiSig uses the archived Full/source-V uncropped draw0 simulator. Each rendered observation must equal the original received sample values before it is compared. Include original raw, split simulated noiseless signal at the same AGC, r92 local025 and r98 teacher025, plus each model with true simulated noise supplied to both stages. Keep the learned channel and priors. Raw and both learned decisions must match their existing archived rows. No TX truth during prediction; independent source CPU scorer only after both freeze. No target, training or formal promotion. N607 preflight verified unused roots and both frozen states and GPU 5/2 free space. Exact replay and checkpoint failures stop the run.

## Completed source V exact replay

VERIFIED. Real-checkpoint no-query smoke passed on both sides. N607 controller 127655 and prediction workers 127698/127699 ran on GPUs 5/2. Both sides bit-exactly reproduced all received samples and all historical raw/r92/r98 decisions before the separate CPU scorer (PID 130812) opened source V truth. Archive transfer verified and remote compile passed. Target reads: 0.

| Dataset | Scene | Raw | No added noise | R92 | R92 with known noise | R98 | R98 with known noise | Strongest recovery reference |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| lora | clean | 593 | 593 | 582 | 585 | 589 | 591 | 594 |
| lora | practical_low_suburban | 447 | 578 | 459 | 544 | 454 | 541 | 519 |
| lora | practical_low_urban | 287 | 534 | 291 | 410 | 294 | 385 | 377 |
| wisig | clean | 592 | 592 | 591 | 592 | 591 | 592 | 591 |
| wisig | practical_low_suburban | 541 | 553 | 541 | 555 | 540 | 556 | 578 |
| wisig | practical_low_urban | 354 | 413 | 360 | 405 | 359 | 409 | 511 |

Counts are per 600 physical source packets. “No added noise” preserves the originally recorded ground IQ residual noise and the simulator receiver/channel action. The oracle is counterfactual only, never a deployment path. Clean has zero true added noise; the nearly zero logged RMS value is a metric floor.

| Dataset | Scene | Intervention vs fixed control | Repaired | Harmed | Net pp [95% CI] |
|---|---|---|---:|---:|---|
| lora | clean | noiseless_observation vs raw | 0 | 0 | +0.00 [+0.00, +0.00] |
| lora | clean | r92_known_noise vs r92 | 8 | 5 | +0.50 [-0.67, +1.67] |
| lora | clean | r98_known_noise vs r98 | 6 | 4 | +0.33 [-0.67, +1.33] |
| lora | practical_low_suburban | noiseless_observation vs raw | 138 | 7 | +21.83 [+18.33, +25.33] |
| lora | practical_low_suburban | r92_known_noise vs r92 | 96 | 11 | +14.17 [+11.17, +17.50] |
| lora | practical_low_suburban | r98_known_noise vs r98 | 96 | 9 | +14.50 [+11.67, +17.83] |
| lora | practical_low_urban | noiseless_observation vs raw | 268 | 21 | +41.17 [+36.50, +45.50] |
| lora | practical_low_urban | r92_known_noise vs r92 | 144 | 25 | +19.83 [+15.91, +23.83] |
| lora | practical_low_urban | r98_known_noise vs r98 | 116 | 25 | +15.17 [+11.67, +19.00] |
| wisig | clean | noiseless_observation vs raw | 0 | 0 | +0.00 [+0.00, +0.00] |
| wisig | clean | r92_known_noise vs r92 | 1 | 0 | +0.17 [+0.00, +0.50] |
| wisig | clean | r98_known_noise vs r98 | 1 | 0 | +0.17 [+0.00, +0.50] |
| wisig | practical_low_suburban | noiseless_observation vs raw | 21 | 9 | +2.00 [+0.33, +3.83] |
| wisig | practical_low_suburban | r92_known_noise vs r92 | 18 | 4 | +2.33 [+0.83, +3.83] |
| wisig | practical_low_suburban | r98_known_noise vs r98 | 20 | 4 | +2.67 [+1.17, +4.17] |
| wisig | practical_low_urban | noiseless_observation vs raw | 89 | 30 | +9.83 [+6.25, +13.33] |
| wisig | practical_low_urban | r92_known_noise vs r92 | 67 | 22 | +7.50 [+4.50, +10.59] |
| wisig | practical_low_urban | r98_known_noise vs r98 | 72 | 22 | +8.33 [+5.17, +11.50] |

| Dataset | Scene | R60 train U noise / observation RMS median | Exact V noise / observation RMS median |
|---|---|---:|---:|
| lora | practical_low_suburban | 0.0732 | 0.0736 |
| lora | practical_low_urban | 0.3906 | 0.3981 |
| wisig | practical_low_suburban | 0.0744 | 0.0745 |
| wisig | practical_low_urban | 0.4510 | 0.3914 |

Training summaries reuse a fixed 600-packet receiver-balanced draw from the legal R60 U cache, using the R64 seed and the same RMS ratio. Broad noise-dose distributions overlap (full quantiles in source-u-noise-summary.json and prediction.json); median similarity alone does not establish full channel equivalence. LoRa low urban exact additive noise in R92 already exceeds the archived strong comparator (410 vs 377/600), but direct noise-free observed IQ is far better (534/600). WiSig low urban removes a substantial error component but still trails the best registered control by 98/600 in the direct noise-free readout. This separates a learnable noise estimation opportunity from a remaining WiSig physical transformation/solver question.
