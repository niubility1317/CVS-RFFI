# Frozen long-context receive-phase source diagnostic

- run_id：`20261206-diagnostic-context-estimate-lora-wisig-s2026120541-r17`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

On each dataset separately, compare frozen r16 context05/context40 and r14 phase05 estimates against legal simulated signal for 60 held-out source-U packets.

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

VERIFIED on each dataset separately: 60 held-out source-U packets, no TX labels, source V or target access. Both r16 models and the r14/phase05 parent were frozen; no training was performed. The FFT frequency reference uses source simulation only and is not an inference input.

| Dataset | Model | Low-urban absolute frequency error p50 / p95 (cycles per packet) | Low-urban relative action error p50 / p95 |
|---|---|---:|---:|
| lora | context05 | 0.3515 / 7.0296 | 1.4299 / 2.5238 |
| lora | context40 | 0.3307 / 7.0653 | 1.4406 / 2.5817 |
| lora | parent | 0.7536 / 6.7524 | 1.4445 / 2.9375 |

lora reference absolute frequency p50/p95: [0.75, 6.75]; count above 8 cycles: 0/60.

| wisig | context05 | 0.0008 / 0.0020 | 1.1103 / 1.8715 |
| wisig | context40 | 0.0009 / 0.0021 | 1.1102 / 1.8714 |
| wisig | parent | 0.0004 / 0.0010 | 1.1104 / 1.8719 |

wisig reference absolute frequency p50/p95: [0.0, 0.0]; count above 8 cycles: 2/60.

Long context reduced median LoRa frequency error relative to the parent but the action error remained large and paired source classification declined. This source-only panel supports a mechanism diagnosis, not a target-domain performance claim. Investigate output phase-coordinate alignment and operator error.

Readback: `E:\type10-7\local_artifacts\20261206-diagnostic-context-estimate-lora-wisig-s2026120541-r17`.
