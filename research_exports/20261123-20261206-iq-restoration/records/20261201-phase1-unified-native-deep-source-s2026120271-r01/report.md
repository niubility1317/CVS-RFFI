# Deep optimization of the original native two-path model under paired practical shifts

- run_id：`20261201-phase1-unified-native-deep-source-s2026120271-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Adapt the source-selected native terminal gain or final posterior decoder in the qualified original model, using the same source-only two-condition robustness objective.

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

## 双侧末级适配七景结果

N607 两侧训练、冻结及七景预测 VERIFIED。每侧 2,560 个源 U 物理包，每包两种不同 practical。用冻结识别器在原强分支失配时提高同包 Clean 类别间隔，在已匹配时保持判决分布，同时约束相对波形变化。两侧保持参考原生 I/Q。源 U 真实 TX、源 V 和目标读取均为 0。

固定强分支与适配分支使用相同求解和频带路径。旧正式规则按原代码口径列在同一包上。每侧 256 个未参与拟合的源 U 物理包。表中为与同包 Clean 直通判决一致的数量。

### LoRa

更新 11,233 个末级参数。数据准备、固定参照、优化、观测模拟和预测分别耗时 81.31／34.31／94.24／38.28／92.36 秒。

| 场景 | 旧正式规则 | 固定强分支 | 末级适配 | 末级适配＋直通保护 | 适配＋保护对强分支改对／改错 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 256 | 248 | 248 | 256 | 8／0 |
| High | 234 | 234 | 234 | 234 | 0／0 |
| Mid | 226 | 226 | 226 | 226 | 0／0 |
| Low suburban | 218 | 218 | 218 | 218 | 0／0 |
| High urban | 226 | 226 | 226 | 226 | 0／0 |
| Mid urban | 189 | 189 | 189 | 189 | 0／0 |
| Low urban | 166 | 166 | 166 | 166 | 0／0 |

带保护版六景相对固定强分支 +0，相对旧正式规则 +0。

### WiSig

更新 30,178 个末级参数。数据准备、固定参照、优化、观测模拟和预测分别耗时 42.58／10.88／79.10／5.17／19.50 秒。

| 场景 | 旧正式规则 | 固定强分支 | 末级适配 | 末级适配＋直通保护 | 适配＋保护对强分支改对／改错 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 256 | 256 | 256 | 256 | 0／0 |
| High | 249 | 255 | 254 | 254 | 0／1 |
| Mid | 244 | 247 | 248 | 248 | 1／0 |
| Low suburban | 247 | 250 | 252 | 252 | 2／0 |
| High urban | 242 | 249 | 248 | 248 | 0／1 |
| Mid urban | 231 | 235 | 235 | 235 | 2／2 |
| Low urban | 227 | 227 | 227 | 227 | 3／3 |

带保护版六景相对固定强分支 +1，相对旧正式规则 +24。

## 结论

LoRa 六景对固定实增益持平，WiSig 六景对固定 R17 净增 1 条。WiSig 相对旧选路净增 24 条，其中 23 条来自采用固定强分支。LoRa 源域 Clean 中，保留原 0.90 保护使判决从固定强分支 248 条恢复到 256 条。这一变化与旧正式规则相同。两侧低城区对固定强分支持平，本候选未通过双侧晋级。
