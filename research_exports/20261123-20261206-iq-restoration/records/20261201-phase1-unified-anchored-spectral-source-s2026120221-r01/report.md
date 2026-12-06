# Common phase-preserving magnitude contribution at native output

- run_id：`20261201-phase1-unified-anchored-spectral-source-s2026120221-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Keep the phase of the lawful stronger source recovery branch and introduce a bounded normalized spectral amplitude contrast from the other path.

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

## 双侧七景结果

N607 两侧真实源接口、逐景预测和读回均核验为 VERIFIED。各侧使用 256 个独立源 U 物理包，比较与同包 Clean 直通判决一致的次数。使用同一个冻结骨架，固定各自合法源拟合选出的强分支相位。两档以正实系数引入另一分支幅度，直通保护保持相同。两侧训练、真实源 U TX、源 V 和目标访问均为 0。

### LoRa

| 场景 | 直通 | 受保护锚点 | 0.125 幅度融合 | 改对／改错 | 0.25 幅度融合 | 改对／改错 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 256 | 256 | 256 | 0／0 | 256 | 0／0 |
| High | 238 | 248 | 243 | 3／8 | 224 | 3／27 |
| Mid | 211 | 231 | 208 | 2／25 | 188 | 7／50 |
| Low suburban | 206 | 222 | 213 | 7／16 | 194 | 9／37 |
| High urban | 226 | 233 | 228 | 3／8 | 214 | 3／22 |
| Mid urban | 160 | 184 | 173 | 5／16 | 160 | 8／32 |
| Low urban | 124 | 155 | 147 | 7／15 | 139 | 16／32 |

两档六景净差分别为 -61／-154 条。准备和预测分别耗时 60.75／65.09 秒。

### WiSig

| 场景 | 直通 | 受保护锚点 | 0.125 幅度融合 | 改对／改错 | 0.25 幅度融合 | 改对／改错 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 256 | 256 | 256 | 0／0 | 256 | 0／0 |
| High | 238 | 252 | 254 | 2／0 | 254 | 2／0 |
| Mid | 232 | 251 | 251 | 0／0 | 251 | 1／1 |
| Low suburban | 231 | 250 | 250 | 1／1 | 249 | 1／2 |
| High urban | 232 | 252 | 251 | 1／2 | 251 | 1／2 |
| Mid urban | 195 | 239 | 244 | 5／0 | 241 | 5／3 |
| Low urban | 149 | 217 | 214 | 4／7 | 216 | 7／8 |

两档六景净差分别为 +3／+1 条。准备和预测分别耗时 38.91／9.02 秒。

## 筛查结论

两档均保持双侧 Clean。LoRa 六景全部下降，0.125 和 0.25 分别净减 61 和 154 条。WiSig 六景各净增 3 和 1 条，低城区各净减 3 和 1 条。两档均未达到双侧预登记晋级线。此对照表明在当前两个冻结恢复分支之间，单纯向强分支引入另一分支的归一化幅度缺少稳定收益。
