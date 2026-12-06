# Common alignment and real-linear measurement fusion at the native IQ grid

- run_id：`20261201-phase1-unified-measurement-fusion-source-s2026120251-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Combine the stronger branch with the aligned orthogonal part of the other frozen branch. Use the same original posterior action and noise variance once to limit the amount.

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

## 双侧冻结源域结果

两侧运行 VERIFIED。每侧使用另取的 256 个物理源 U 样本，七景同包对照。默认分支由合法源拟合确定。每批只计算一次两个分支和一次通道估计。训练、源 V、源 U 真值、目标数据读取均为 0。

对齐限 ±32 点，波形的复比例在有效重叠区拟合。融合方向剔除与锚点同向的复分量。物理控制和融合均沿估计通道残差下降方向取实数非负步长，受估计方差和 5%／15% RMS 幅度约束。下表为相对受保护锚点、与同包 Clean 一致判决的改对／改错。

### LoRa

| 场景 | 默认判对 | 物理 5% | 物理 15% | 融合 5% | 融合 15% | 对齐相关度中位数 | 位移绝对值中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 256 | 0／0 | 0／0 | 0／0 | 0／0 | 0.9999 | 0 |
| High | 238 | 1／7 | 3／30 | 1／6 | 2／21 | 0.8722 | 0 |
| Mid | 233 | 2／9 | 5／27 | 2／10 | 1／25 | 0.5041 | 1 |
| Low suburban | 228 | 2／10 | 7／20 | 0／9 | 1／22 | 0.4664 | 1 |
| High urban | 231 | 3／10 | 5／20 | 1／11 | 2／23 | 0.6885 | 0 |
| Mid urban | 194 | 5／11 | 11／32 | 2／6 | 5／16 | 0.4304 | 1 |
| Low urban | 165 | 6／4 | 11／16 | 0／2 | 0／9 | 0.2342 | 1 |

四组六景净差为 -32／-103／-38／-105 条。5% 融合的低城区实际修正中位数为 0.4069% RMS。准备和七景预测分别用时 58.07／69.10 秒。

### WiSig

| 场景 | 默认判对 | 物理 5% | 物理 15% | 融合 5% | 融合 15% | 对齐相关度中位数 | 位移绝对值中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 256 | 0／0 | 0／0 | 0／0 | 0／0 | 0.9995 | 0 |
| High | 251 | 0／1 | 0／1 | 0／0 | 0／0 | 0.9970 | 24 |
| Mid | 244 | 3／2 | 3／3 | 0／0 | 0／0 | 0.9960 | 24 |
| Low suburban | 247 | 2／2 | 2／2 | 0／1 | 0／1 | 0.9940 | 24 |
| High urban | 252 | 1／2 | 1／2 | 0／0 | 0／0 | 0.9967 | 24 |
| Mid urban | 240 | 3／1 | 3／1 | 0／0 | 0／0 | 0.9838 | 24 |
| Low urban | 232 | 1／2 | 1／2 | 1／1 | 1／1 | 0.8590 | 24 |

四组六景净差为 +0／-1／-1／-1 条。5% 融合的低城区实际修正中位数为 0.9199% RMS。准备和七景预测分别用时 39.33／7.50 秒。

## 结论

估计接收残差所支持的方向在双侧均未带来稳定的逐包识别收益。两档融合保持 Clean，六景净差 LoRa 为 −38／−105 条，WiSig 为 −1／−1 条。低城区中 LoRa 与 WiSig 的对齐相关度中位数分别为 0.2342 和 0.8590，位移绝对值中位数为 1 和 24 点。WiSig 的两档步长经估计通道和方差限制后，判决变化相同。无条件接收域下降与发射机识别一致不是同一个优化目标，本轮四组均未达到预登记晋级线。
