# Held-out source-U local waveform diagnostic

- run_id：`20261206-diagnostic-local-waveform-lora-wisig-s2026120541-r93`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Before r92 source results, preregister evaluation on 60 own-side held-out source-U packets and two simulated views, using r92 local025/local100 and matched r83 overlap100 frozen weights. Measure local 32/128-block waveform error, clean decision preservation, and agreement with clean frozen-reader prediction as unlabeled proxy. No source truth, target or training.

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

## Preregistered method

Before r92 source-V scoring, fix both local variants and same-side r83 overlap100. On each side, use 60 own-side source-U physical packets that do not overlap r60 actual training IDs, with two simulated difficult scenes. Compute per-packet 32/128-block relative waveform error with the exact training denominator; report paired receiver-stratified bootstrap intervals, clean decision preservation, noisy recovery vs clean frozen-reader agreement and known simulated noise. Reader agreement is an unlabeled proxy. No source truth, target or training. Independent P0/P1 review found no blocker; focused formula and native-length tests passed. Launch only after r92 weights and source evaluation are frozen, with confirmed resources and no-query checkpoint smoke.

## Remote preflight

r92 and r83 SOURCE_SCORED and target_reads=0. Run and release paths are unused; GPUs 5/2 have 5968/11380 MiB free, available RAM 263622 MiB. Release commit 4e5cc62a28385866366c9764430d396b8d91259b includes the same reviewed code.

## Held-out source-U results

60 held-out physical packets per side in two simulated scenes. No TX truth, source V, target or training. Clean decision agreement compares the frozen recognizer decisions on recovered and original clean input as an unlabeled proxy.

| Dataset | Scene | Model | Local error median | Paired median delta vs r83 [95% CI] | Clean input decision preserved / 60 | Noisy recovery vs clean decision / 60 |
|---|---|---|---:|---|---:|---:|
| lora | practical_low_suburban | r83_overlap100 | 1.168679 | 0.000000 [0.000000, 0.000000] | 60 | 22 |
| lora | practical_low_suburban | local025 | 1.152298 | -0.001835 [-0.003120, -0.000987] | 60 | 24 |
| lora | practical_low_suburban | local100 | 1.121411 | -0.008085 [-0.012211, -0.005061] | 60 | 25 |
| lora | practical_low_urban | r83_overlap100 | 1.238010 | 0.000000 [0.000000, 0.000000] | 60 | 17 |
| lora | practical_low_urban | local025 | 1.231333 | -0.010729 [-0.020250, -0.002689] | 60 | 17 |
| lora | practical_low_urban | local100 | 1.213641 | -0.024204 [-0.057888, -0.013514] | 60 | 18 |
| wisig | practical_low_suburban | r83_overlap100 | 0.010468 | 0.000000 [0.000000, 0.000000] | 60 | 51 |
| wisig | practical_low_suburban | local025 | 0.010375 | -0.000077 [-0.000110, -0.000053] | 60 | 51 |
| wisig | practical_low_suburban | local100 | 0.010254 | -0.000207 [-0.000297, -0.000139] | 60 | 52 |
| wisig | practical_low_urban | r83_overlap100 | 0.397425 | 0.000000 [0.000000, 0.000000] | 60 | 37 |
| wisig | practical_low_urban | local025 | 0.393315 | -0.004169 [-0.008352, -0.001337] | 60 | 37 |
| wisig | practical_low_urban | local100 | 0.391250 | -0.008077 [-0.014936, -0.000997] | 60 | 36 |

Local error decreased across both sides and both simulated scenes; clean decisions were preserved on all 60 samples. Clean-decision agreement changes are small and source-V accuracy does not establish a matched dual-side gain. Confidence intervals are 1,500-resample receiver-stratified paired-median intervals.

Remote state COMPLETE, real-checkpoint no-query smoke PASS both sides, source_truth_reads=0, target_reads=0; release archive VERIFIED and remote compile PASS.
