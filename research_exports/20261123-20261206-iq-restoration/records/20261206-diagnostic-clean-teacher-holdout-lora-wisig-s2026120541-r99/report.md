# Frozen teacher guidance on distinct held-out source-U IQ

- run_id：`20261206-diagnostic-clean-teacher-holdout-lora-wisig-s2026120541-r99`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Compare same-side frozen R92 and both R98 arms on a fixed 120-packet source-U holdout per dataset that excludes the actual r60 fitting pool and old 60-packet oracle panel. Two simulated scenes and two noisy observations. Clean F decision is a proxy; no TX truth, source V, target or training.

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

## Preregistered held-out check

Before r98 scoring, fix two r98 arms and r92 local025 on each dataset. Draw 24 own-side U packets per receiver from the complement of actual r60 training and the previous 60 oracle packets (120 per side). Simulate the two hard scenes with two same-packet noise views. Compare Clean decision preservation, disturbed-to-Clean KL and paired F decision changes by the original Clean .95 confidence rule. The bootstrap resamples physical packet pairs within source receiver. No training and no source V, TX truth or target read. Focused checks passed; run only after frozen r98 source-scored state and N607 readback.

## Remote preflight

Both r92 and r98 SOURCE_SCORED with zero target reads. Both remote paths unused and GPUs 5/2 had 6076/10796 MiB free. Independent P0/P1 review passed. Actual release commit f108d8d6ca71a7c7c6444cdb5ff1980c64ddc88d contains the same reviewed code.

## Independent held-out results

Each side used 120 source-U packets, 24 from each of five receivers. All are disjoint from the current candidate fit pool and the earlier oracle panel. There are two noisy observations per packet and each scene, giving 240 paired views, with confidence intervals clustered at the physical-packet level. Clean agreement uses 120 outputs. Scores below measure agreement with the same frozen F on original Clean; they do not use true TX.

| Side | Scene | Readout | Disturbed agreement / 240 | Clean agreement / 120 | Mean KL to original Clean | Agreement vs r92 pp [95% CI] |
|---|---|---|---:|---:|---:|---|
| lora | practical_low_suburban | raw | 123 | 120 | 2.0939 | +4.58 [+0.42, +8.75] |
| lora | practical_low_suburban | r92_local025 | 112 | 116 | 2.0533 | +0.00 [+0.00, +0.00] |
| lora | practical_low_suburban | teacher025 | 123 | 120 | 1.7850 | +4.58 [+1.03, +9.17] |
| lora | practical_low_suburban | teacher100 | 120 | 118 | 1.7467 | +3.33 [-1.25, +8.14] |
| lora | practical_low_urban | raw | 89 | 120 | 2.5532 | -1.67 [-5.42, +2.08] |
| lora | practical_low_urban | r92_local025 | 93 | 116 | 2.5820 | +0.00 [+0.00, +0.00] |
| lora | practical_low_urban | teacher025 | 97 | 120 | 2.2290 | +1.67 [-2.08, +5.42] |
| lora | practical_low_urban | teacher100 | 100 | 118 | 2.2330 | +2.92 [-0.83, +6.67] |
| wisig | practical_low_suburban | raw | 200 | 120 | 0.3410 | -1.25 [-3.33, +0.42] |
| wisig | practical_low_suburban | r92_local025 | 203 | 120 | 0.3537 | +0.00 [+0.00, +0.00] |
| wisig | practical_low_suburban | teacher025 | 203 | 120 | 0.3499 | +0.00 [+0.00, +0.00] |
| wisig | practical_low_suburban | teacher100 | 203 | 120 | 0.3407 | +0.00 [+0.00, +0.00] |
| wisig | practical_low_urban | raw | 156 | 120 | 0.7408 | -4.17 [-7.92, -0.42] |
| wisig | practical_low_urban | r92_local025 | 166 | 120 | 0.7476 | +0.00 [+0.00, +0.00] |
| wisig | practical_low_urban | teacher025 | 164 | 120 | 0.7431 | -0.83 [-2.50, +0.83] |
| wisig | practical_low_urban | teacher100 | 168 | 120 | 0.7331 | +0.83 [-1.67, +3.33] |

LoRa 0.25 returned all 120 clean decisions versus 116 for r92. Its low-suburban proxy agreement improved 112 to 123/240 (95% interval +1.03 to +9.17 pp) and equaled unprocessed observed IQ. In low urban the two weights improved 93 to 97 and 100/240, but intervals cross zero. KL decreased in both LoRa scenes. WiSig low suburban stayed at 203/240 for all three restored readouts. Low urban ranged from 164 to 168/240 versus r92 166, intervals cross zero. Confidence strata comprised 111/120 qualified LoRa and 113/120 qualified WiSig, with 9 and 7 low-confidence packets respectively; see readback for strata. No claim of real TX accuracy follows from these proxy counts.

N607 controller 115404, workers 115433/115434 on GPUs 5/2. Release SHA and compile passed. Both genuine frozen-reader smokes passed and the remote state/readbacks prove both complete with zero target or truth accesses.
