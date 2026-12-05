# Frozen boundary-augmentation source-V timing readout

- run_id：`20261206-diagnostic-boundary-v-timing-lora-wisig-s2026120541-r25`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Count timing gate selections for each r24 zero50/zero100 model and the r20 fir36 parent on the same 600 source-V physical packets per side and three views, without TX labels or target data.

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

## Frozen source-V timing readout

VERIFIED: each dataset contributes its own 600 previously frozen source-V packets per scene. Only selected received IQ and frozen same-side timing modules were read. No source labels, target data, classifier or training were used.

| Dataset | Scene | r20 fir36 | r24 zero50 | r24 zero100 |
|---|---|---:|---:|---:|
| lora | clean | 0/600 | 0/600 | 0/600 |
| lora | practical_low_suburban | 0/600 | 0/600 | 0/600 |
| lora | practical_low_urban | 0/600 | 1/600 | 9/600 |
| wisig | clean | 0/600 | 2/600 | 1/600 |
| wisig | practical_low_suburban | 439/600 | 292/600 | 1/600 |
| wisig | practical_low_urban | 212/600 | 137/600 | 0/600 |

These are gate-selection counts, not timing accuracy. The WiSig zero100 model almost always keeps the source-V time origin and had a smaller low-urban edit p95 (0.336 versus 1.418 for zero50); its source hard-view score was higher, while LoRa degraded. This association does not isolate cause or establish a deployable switch. A shared continuous timing operator or consistent timing representation may be investigated using frozen readouts and same-budget training, with no dataset-specific routing.

Readback: `E:\type10-7\local_artifacts\20261206-diagnostic-boundary-v-timing-lora-wisig-s2026120541-r25`.
