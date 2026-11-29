# 双专家困难包直接恢复目标筛查

- run_id：`20261129-phase1-shared-jointfailure-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧小规模目标预测冻结并独立评分，均未通过原筛查门槛；按用户最新要求，正式全矩阵已单独固定并启动。

## 目的与对照

固定两侧 1000 步恢复权重，直接输出当前包恢复 IQ 后经各自冻结默认头识别。LoRa b200_2 位置 200..399 共 200 包、WiSig 1-1 在固定 2000 包预测池内 259 包均为已曝光开发面板；clean 和低城区对照直通、R17、实增益、WiSig 原 DURA／LoRa R69 源适配，预测全部冻结后独立评分。低城区对每个可用对照两半区各净增至少 2 包、clean 净损失最多 2 包才进入另行登记的未用样本复核。另报告四对照全错时新纠错和强对照原本正确时新增错误，作为机制诊断；不得以诊断替代门槛。GPU 3/7 各至少 8192 MiB 可用，实测时延待测。代码 `3079e37a670596b14ff418935b671d0d658a88d5`。

固定源训练共同恢复权重直接输出 IQ，进行困难场景和 clean 同包目标筛查。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

发布归档传输 VERIFIED、远端编译 PASS；目标接力控制器 955072，WiSig 预测 worker 981705/GPU 3、LoRa 预测 worker 1003326/GPU 7；两侧真实 checkpoint smoke 通过，预测已冻结并独立评分。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧小样本目标预测全部固定后独立评分，均未达到原困难场景筛查门槛。用户最新要求直接进行正式测试，完整矩阵和候选权重在读取本轮筛查分数前已固定并启动。

| 数据集／视图 | 输入 | R17 | 实增益 | DURA／适配 | 困难包候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa clean，n=200 | 200 | 200 | 200 | 200 | 200 |
| LoRa 低城区，n=200 | 91 | 51 | 118 | 95 | 117 |
| WiSig clean，n=259 | 226 | 226 | 218 | 227 | 228 |
| WiSig 低城区，n=259 | 139 | 182 | 116 | 172 | 182 |

LoRa 低城区相对实增益改对 4、改错 5，净 -1，半区 0/-1，配对 bootstrap 95% 区间 -7 至 +5 包；相对 LoRa R69 适配净 +22。WiSig 低城区相对 R17 改对 10、改错 10，净 0，半区 +2/-2，区间 -9 至 +9 包；相对 DURA 改对 25、改错 15，净 +10，区间 -2 至 +22 包。LoRa clean 相对各对照净 0；WiSig clean 相对 DURA 改对 2、改错 1，净 +1，区间 -2 至 +4 包。

LoRa 低城区 TX 1 候选 6/15、实增益 8/15；WiSig TX 5 候选 34/48、R17 37/48，TX 1 候选 11/48、R17 7/48。WiSig 低城区三个日期候选为 63/81、51/81、68/97，R17 为 62/81、51/81、69/97。完整逐 TX、日期和对照配对结果见 `E:/type10-7/local_artifacts/20261129-phase1-shared-jointfailure-target-pilot-s2026112957-r01/score-local/{lora,wisig}/target-score.json`。

本面板与 WiSig 历史真值文件已曝光；这些结果不可代表完整七景或其他接收机。正式全矩阵见[正式测试报告](../20261129-phase1-shared-jointfailure-formal-s2026112957-r01/report.md)，当前正在预测，正式独立评分未完成。

## 交接

按用户最新要求继续已预登记的正式矩阵，不使用本次筛查结果更换模型或改变测试范围。
