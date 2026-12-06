# Practical 粗恢复与后段独立替换

- run_id：`20261202-phase1-unified-practical-stage-attribution-source-s2026122091-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Keep half-strength updating at one stage only: coarse or refinement. Preserve all native inference and stage order. Full paired small source V screens and the changed-decision attribution subset from the earlier expanded source V.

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


## 阶段替换与同包归因

**VERIFIED。** LoRa 1,200 包、WiSig 1,800 包完成 Clean 加六景独立源 V 评分，八条原读出逐项复用。扩大面板只复放原参照和半强度既有判决发生变化的 LoRa 844 与 WiSig 1,887 个包景，旧判决逐条复现后独立读源真值。正式目标读取量、训练步数均为 0。

| 数据集与候选 | Clean 净纠错 | 六景净纠错 | 低城区净纠错 | 六景 95% 配对区间（百分点） |
| --- | ---: | ---: | ---: | --- |
| LoRa 仅粗恢复更新 | 0 | +6 | +3 | −0.1250 至 +0.2917 |
| LoRa 仅后段更新 | 0 | 0 | 0 | 0 至 0 |
| WiSig 仅粗恢复更新 | 0 | +11 | +3 | −0.0463 至 +0.2593 |
| WiSig 仅后段更新 | 0 | +17 | +5 | −0.0185 至 +0.3336 |

LoRa 扩大条件子集中，原半强度六景的 284 次改对和 281 次改错都随粗恢复更新复现，后段更新全部保留原参照判决。当中索引 2 的 104 个已知改错包景也由粗恢复更新复现。WiSig 原 913 次改对中，仅后段更新保留 582 次，仅粗恢复保留 375 次。原 622 次改错中，两种单段分别撤回 237 次和 388 次。该子集仅说明已知判决变动的来源，单段候选整体指标以完整小面板为准。

两项单段均未达到双侧源域条件。由用户明确要求，当前比较最好的共同半强度方案另行固定并重训，正式结果独立登记。

