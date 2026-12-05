# Frozen shared receive-phase estimation diagnostic

- run_id：`20261206-diagnostic-phase-estimate-lora-wisig-s2026120541-r15`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

On each dataset separately, compare r14 phase0 and phase05 and r07 noise64 phase estimates and action residual against legal simulated signals for 60 held-out source-U packets per dataset.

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

## Frozen source-U phase diagnosis

VERIFIED on each dataset separately: 60 held-out source-U packets, no TX labels, source V or target access. Both r14 checkpoints and r07/noise64 were frozen; no training was performed. The reference frequency is the r13 FFT estimate using the clean reference and known simulated signal, not a formal-inference input.

| Dataset | Model | Low-urban absolute frequency error p50 / p95 (cycles per packet) | Low-urban relative action error p50 / p95 |
|---|---|---:|---:|
| lora | phase0 | 0.7536 / 6.8160 | 1.3962 / 2.9307 |
| lora | phase05 | 0.7536 / 6.7524 | 1.4445 / 2.9375 |
| lora | parent | 0.7527 / 6.7505 | 1.3991 / 2.9553 |

lora reference absolute frequency p50/p95: [0.75, 6.75]; count above 8 cycles: 0/60.

| wisig | phase0 | 0.0004 / 0.0010 | 1.1103 / 1.8719 |
| wisig | phase05 | 0.0004 / 0.0010 | 1.1104 / 1.8719 |
| wisig | parent | 0.0004 / 0.0007 | 1.1110 / 1.8730 |

wisig reference absolute frequency p50/p95: [0.0, 0.0]; count above 8 cycles: 2/60.

The LoRa frequency error is comparable to the reference magnitude, consistent with an estimator that generally stays near zero. Phase supervision in this form did not resolve the receive-action error or the paired classification gap. The small, source-only panel supports a diagnosis, not a target-domain performance claim.

Readback: `E:\type10-7\local_artifacts\20261206-diagnostic-phase-estimate-lora-wisig-s2026120541-r15`.
