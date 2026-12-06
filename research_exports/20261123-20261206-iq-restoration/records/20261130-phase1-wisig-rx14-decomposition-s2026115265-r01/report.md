# WiSig RX14-7 formal error attribution

- run_id：`20261130-phase1-wisig-rx14-decomposition-s2026115265-r01`
- group_id：`phase1-wisig-formal-rx-decomposition`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED

## 目的与对照

Reuse the complete formal four-phase predictions. On the 2,400 previously scored RX14-7 physical IDs, predict only the fixed R38 anchor and the source-frozen single orientation on clean and practical_low_urban. Use matching direct, fixed DURA, and real gain controls. No fitting or promotion.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

RX14-7 同包分解已完成，冻结产物和独立评分见下。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 同包独立评分

沿用 RX14-7 已登记的 2,400 个开发包。四相读出逐行取自正式冻结预测。单相位和 R38 预测冻结后再连接真值。

| 方法 | 低城区 | Clean |
|---|---:|---:|
| 输入直通 | 44.708% | 77.333% |
| DURA | 65.792% | 77.958% |
| 实增益 | 38.042% | 75.708% |
| R38 锚点 | 59.500% | 77.083% |
| 单相位 | 58.792% | 77.500% |
| 四相平均 | 58.708% | 77.458% |

| 同包比较 | 场景 | 改对 | 改错 | 净变化 | 95% 配对区间（百分点） |
|---|---|---:|---:|---:|---|
| R38 锚点 对 DURA | clean | 2 | 23 | -21 | -1.292 至 -0.500 |
| R38 锚点 对 DURA | practical_low_urban | 141 | 292 | -151 | -7.958 至 -4.542 |
| 单相位 对 R38 锚点 | clean | 13 | 3 | +10 | +0.125 至 +0.750 |
| 单相位 对 R38 锚点 | practical_low_urban | 93 | 110 | -17 | -1.917 至 +0.458 |
| 四相平均 对 单相位 | clean | 64 | 65 | -1 | -0.958 至 +0.958 |
| 四相平均 对 单相位 | practical_low_urban | 88 | 90 | -2 | -1.167 至 +0.959 |
| 四相平均 对 R38 锚点 | clean | 72 | 63 | +9 | -0.583 至 +1.375 |
| 四相平均 对 R38 锚点 | practical_low_urban | 38 | 57 | -19 | -1.583 至 +0.042 |
| 四相平均 对 DURA | clean | 57 | 69 | -12 | -1.375 至 +0.459 |
| 四相平均 对 DURA | practical_low_urban | 135 | 305 | -170 | -8.750 至 -5.375 |
| 单相位 对 DURA | clean | 3 | 14 | -11 | -0.792 至 -0.125 |
| 单相位 对 DURA | practical_low_urban | 128 | 296 | -168 | -8.626 至 -5.292 |

[独立评分与逐项配对](artifact/readback/diagnosis-score.json)
