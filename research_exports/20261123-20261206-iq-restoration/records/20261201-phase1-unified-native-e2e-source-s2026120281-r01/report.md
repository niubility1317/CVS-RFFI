# Formal adapter with native CUDA Graph and original frozen reader

- run_id：`20261201-phase1-unified-native-e2e-source-s2026120281-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Opt in to accelerated execution in the exact formally used adapter, then compare and time the complete G+F source pipeline.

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

## 原评测入口端到端时延

N607 两侧结果 VERIFIED。通过原正式适配器显式启用 Graph，使用同一源选路由和冻结权重，接相同冻结识别器及预处理。每侧使用固定缓存中的 64 个源 U 物理包及其成对 Clean 和受扰观察。两侧各 128 条识别判决与原执行逐包一致。恢复器、原识别器及其预处理均计入时延。同步边界中保留图回放、独立输出存储、检查与输出。

各批量每路径热身 6 次，交替顺序完成 36 次同步计时。单位为毫秒。

| 数据集 | 批量 | 原执行中位数／P95 | 加速执行中位数／P95 | 中位数加速比 |
| --- | ---: | ---: | ---: | ---: |
| LoRa | 1 | 138.67／150.93 | 50.37／55.40 | 2.75× |
| LoRa | 8 | 165.59／190.49 | 113.88／126.19 | 1.45× |
| WiSig | 1 | 147.46／178.00 | 36.88／47.87 | 4.00× |
| WiSig | 32 | 136.85／156.08 | 54.35／62.67 | 2.52× |

LoRa 最终分数向量逐值一致。WiSig 最大分数差为 1.8060e-5。图首次热身与捕获时间另列在评分产物；上述是稳态同步延迟。指标来自合法源 U 诊断，目标访问与权重更新均为 0。
