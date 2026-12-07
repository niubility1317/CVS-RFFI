# LoRa 固定算子的独立噪声观测平均诊断

- run_id：`20261207-diagnostic-lora-dura-fixed-observation-averaging-s2026112559-r01`
- group_id：`phase1-lora-dura-w24-aperture-gap`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

固定同一物理包、post-sync 接收算子和 AGC，独立重抽 15 份添加噪声。保留原始接收作为第一份，分别取前 2、4、8、16 份复数观测平均，接同一 E104。对照原始一份和无额外噪声信号，只在源 V 诊断。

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

## 独立源域评分

所有独立噪声副本共享同一个源 V 物理包、原接收算子的源信号和 AGC。每组前缀包含原始观测，额外副本由同一模拟条件独立采样。真实源冒烟在算子接口切换前后核对原始接收和无额外噪声波形，判决与原源域归档匹配。

| 冻结读出 | Clean / 300 | 高强度 / 300 | 低城区 / 300 |
|---|---:|---:|---:|
| 原始单份 | 297 | 284 | 150 |
| 2 份平均 | 297 | 289 | 157 |
| 4 份平均 | 297 | 291 | 181 |
| 8 份平均 | 297 | 293 | 197 |
| 16 份平均 | 297 | 294 | 220 |
| 无额外噪声 | 297 | 295 | 270 |

低城区 16 份平均较单份净多 70 包（95% 同包区间 +52 至 +89），约为精准扣噪相对直通净增 120 包的 58.3%。高强度用 16 份平均得到 294/300，精准扣噪是 295/300。源反事实显示，低城区的性能依赖对同一接收信号的更可靠观测。该实验评估模拟源观测的信息增益，未引入任何目标多观测路径。

VERIFIED：真实源冒烟、六路冻结预测及独立源 V 真值评分完成，目标读取为 0。证据见 `local_artifacts/20261207-diagnostic-lora-dura-fixed-observation-averaging-s2026112559-r01/readback/source-scores.json`。
