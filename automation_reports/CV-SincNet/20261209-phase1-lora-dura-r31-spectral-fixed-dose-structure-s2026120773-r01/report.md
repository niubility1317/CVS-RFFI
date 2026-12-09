# LoRa DURA R166 固定剂量方向与结构保真

- run_id：`20261209-phase1-lora-dura-r31-spectral-fixed-dose-structure-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

冻结 R163 和 R155，在 R163 同一实际整包剂量下重估原生 IQ 修正方向。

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

## 固定剂量与独立评分

| 目标读出 | Clean / 480 | 六景 / 2,880 | 低城区 / 480 |
| --- | ---: | ---: | ---: |
| R155 | 457 | 2259 | 263 |
| R156 | 457 | 2254 | 265 |
| R163 | 457 | 2248 | 256 |
| R165 | 457 | 2245 | 259 |
| R166 | 457 | 2251 | 258 |
| 模拟器精准扣噪 | 457 | 2623 | 410 |

| 同包对比 | 六景改对／误改 | 六景净差（95% 区间） | 低城区净差（95% 区间） |
| --- | ---: | ---: | ---: |
| R166 vs R163 | 53／50 | +3（-18 至 +23） | +2（-9 至 +14） |
| R166 vs R155 | 48／56 | -8（-28 至 +12） | -5（-17 至 +7） |
| R166 vs R156 | 56／59 | -3（-23 至 +18） | -7（-19 至 +5） |
| R166 vs R165 | 25／19 | +6（-6 至 +18） | -1（-9 至 +7） |

源 V 三项为 297／1443／167。
源 U 低城区 100 包的增量方向余弦从 0.4403 变为 0.5341，平均整包增量 RMS 差为 3.54e-10。
