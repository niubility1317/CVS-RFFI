# 源教师成对排序共同恢复目标筛查

- run_id：`20261129-phase1-shared-pairrank-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧预测冻结并独立评分，均未通过预登记筛查。

## 目的与对照

逐包从输入、R17、实增益与相位对齐等权 IQ 融合中按源训练可靠度选实际信号，再接各自冻结默认头。预固定 LoRa b200_2 200..399 共 200 包与 WiSig 1-1 在既有 2000 包预测池内 259 包，均已用于研发；clean 与 low urban 对照直通、R17、实增益、WiSig DURA／LoRa R69 源适配。预测齐备后独立评分；困难场景对每个对照两半区各净增至少 2 包，clean 相对每个对照净损失最多 2 包，方可另行预登记预留样本复核。GPU 3/6 至少 8192 MiB 可用；目标和源域权重均不按测试结果选择。代码 `1ed996daae1239b87f9367f20c68634e53d9f2f0`，部署多四次识别器前向和多分支恢复，时延待测。

冻结源域成对排序网络，逐包选择输入、R17、实增益或相位对齐融合 IQ 后筛查。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

发布归档传输 VERIFIED、远端编译 PASS；接力控制器 856662，WiSig 预测 worker 862515/GPU 3、LoRa 预测 worker 874682/GPU 3；真实 checkpoint smoke 均通过，两景预测已冻结并评分。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧预测齐备后独立评分，均未通过困难场景半区门槛。LoRa 的 R69 列是本数据集源训练适配，WiSig 为原 DURA v1。

| 数据集／视图 | 输入 | R17 | 实增益 | DURA／适配 | 排序候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa clean，n=200 | 200 | 200 | 200 | 200 | 200 |
| LoRa 低城区，n=200 | 91 | 51 | 118 | 95 | 117 |
| WiSig clean，n=259 | 226 | 226 | 218 | 227 | 226 |
| WiSig 低城区，n=259 | 139 | 182 | 116 | 172 | 182 |

LoRa 低城区相对实增益改对 0、改错 1，净 -1，半区 0/-1，2000 次配对 bootstrap 95% 区间 -3 至 0 包；相对 LoRa R69 适配改对 37、改错 15，净 +22。WiSig 低城区相对 R17 改对 2、改错 2，净 0，半区 +1/-1，区间 -4 至 +4 包；相对 DURA 改对 24、改错 14，净 +10，区间 -3 至 +22 包。LoRa clean 相对各对照净 0；WiSig clean 相对 DURA 改对 1、改错 2，净 -1，区间 -5 至 +2 包。

LoRa 低城区 TX 9 为 17/27，实增益为 18/27；WiSig 低城区三个日期候选分别为 62/81、53/81、67/97，R17 为 62/81、51/81、69/97。完整逐 TX、日期、同包差异与区间见 `E:/type10-7/local_artifacts/20261129-phase1-shared-pairrank-target-pilot-s2026112957-r01/score-local/{lora,wisig}/target-score.json`。单接收机筛查无法确认跨接收机泛化。

本面板与 WiSig 历史真值文件已曝光，正式验收需排除用于研发的物理样本；预留复核、七景全接收机正式测试和独立正式评分尚未完成，完整部署参数及实测时延待测。

## 交接

两侧均未晋级；保留负结果并另行登记下一项假设，不启动本版权重的完整矩阵。
