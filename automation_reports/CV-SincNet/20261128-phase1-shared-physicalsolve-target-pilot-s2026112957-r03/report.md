# 共同 DURA 与实增益恢复目标域同包小规模测试

- run_id：`20261128-phase1-shared-physicalsolve-target-pilot-s2026112957-r03`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

固定已冻结物理求解融合版，以目标接收机 clean 和低城区同包实际识别筛查。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

### 实际状态与目标测试

状态 TARGET_PILOT_SCORED：N607 代码 `16afbe64e9daca9f36a9a3f5b9043ef187a56aa2`，控制器 4162801，WiSig worker 4162927/GPU 2；真实权重源 U smoke 已通过。归档传输和远端编译通过；LoRa 冻结预测与本机评分直接复用 r02。WiSig 仅改变技术性样本索引及 RX0/1-1 标签映射，以固定均匀盲序号补齐同包预测，推理权重、对照与信道均不变。

r02 失败 scorer 已加载 WiSig 目标真值，随后检查了前 2000 序号的单 TX 覆盖，r03 选点发生在该曝光之后；本次 scorer 的 truth-last 顺序不代表全历史未曝光。r02 和 r03 的 WiSig 所有预测包及 LoRa 前 200 包均须排除在后续预留验收之外。

### 实际目标同包结果

| 数据集 / 接收机 | 场景 | 输入 | R17 | 实增益 | DURA 对照 | 共同融合 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LoRa b200_2，200 包 | clean | 200 | 200 | 200 | 200 | 200 |
| LoRa b200_2，200 包 | 低城区 | 99 | 53 | 127 | 102 | 123 |
| WiSig RX0/1-1，286 包 | clean | 240 | 243 | 232 | 243 | 243 |
| WiSig RX0/1-1，286 包 | 低城区 | 145 | 190 | 122 | 198 | 191 |

LoRa 对照的 102 为该数据集源训练 R69 结构适配，原固定 DURA v1 在 LoRa 合同下不可用。WiSig 的 198 为原固定 DURA v1，执行 `reuse=True, graph=True, native=False`。

LoRa 低城区相对实增益改对 1、改错 5，净 -4（-2.0 个百分点），95% 配对 bootstrap 区间 -9 至 0 包，分半 -2/-2；clean 净 0。WiSig 低城区相对 DURA v1 改对 16、改错 23，净 -7（约 -2.45 个百分点），区间 -19 至 +5 包，分半 +6/-13；相对 R17 改对 6、改错 5，净 +1（区间 -6 至 +7）。WiSig clean 相对 DURA 改对 3、改错 3，净 0。两侧均未通过固定小规模门槛，未完成正式七景验收。

WiSig 低城区 TX 4：融合 41/48、DURA 46/48；TX 2：39/47 对 43/47；TX 3：32/48 对 34/48。全部逐 TX/日期、逐对照配对结果见本机 `local_artifacts/20261128-phase1-shared-physicalsolve-target-pilot-s2026112957-r03/wisig-target-score.json`；LoRa 逐 TX 在 r02 本机评分 JSON。每侧只覆盖一个接收机和两景，不代表六景均值或全接收机成绩。

本次 WiSig r03 scorer 在自身预测固定后读取真值，但 r02 失败 scorer 已提前加载该目标真值，且 r03 样本选择发生于覆盖曝光之后；历史正式测试也已有曝光。本次只能称开发测试，后续验收须排除 r02/r03 预测的 WiSig 包和 LoRa 200 包，并如实说明历史曝光。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
