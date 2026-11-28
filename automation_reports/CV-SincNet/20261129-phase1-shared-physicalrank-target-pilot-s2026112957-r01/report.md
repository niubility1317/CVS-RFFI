# 物理特征成对排序共同恢复目标筛查

- run_id：`20261129-phase1-shared-physicalrank-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧预测冻结并独立评分，均未通过预登记筛查。

## 目的与对照

固定选择器逐包比较四路实际 IQ，再用同数据集冻结默认头分类。LoRa b200_2 的 200..399 共 200 包、WiSig 1-1 在固定 2000 包预测池内 259 包均为已曝光开发面板。clean 和低城区对照直通、R17、实增益、WiSig 原 DURA／LoRa R69 源适配；预测全部冻结后独立评分。低城区相对每个对照两个半区各净增至少 2 包、clean 净损失最多 2 包后，才另行预登记未用样本复核。GPU 3/6 各须至少 8192 MiB。部署含额外四次识别器前向和多分支恢复，端到端时延待测。源码 `d580b1ce7d4bc387fdfa7775c8ff52734d1d7e7f`。

冻结源训练排序网络，利用当前包识别及物理差异选择恢复信号后筛查。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

发布归档传输 VERIFIED、远端编译 PASS；接力控制器 886079，WiSig 预测 worker 889511/GPU 3、LoRa 预测 worker 897331/GPU 3；真实 checkpoint smoke 均通过，两景预测已冻结并评分。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧预测齐备后独立评分，均未通过困难场景半区门槛。LoRa 的 R69 列为本数据集源训练适配，WiSig 为原 DURA v1。

| 数据集／视图 | 输入 | R17 | 实增益 | DURA／适配 | 物理特征候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa clean，n=200 | 200 | 200 | 200 | 200 | 200 |
| LoRa 低城区，n=200 | 91 | 51 | 118 | 95 | 117 |
| WiSig clean，n=259 | 226 | 226 | 218 | 227 | 225 |
| WiSig 低城区，n=259 | 139 | 182 | 116 | 172 | 182 |

LoRa 低城区相对实增益改对 5、改错 6，净 -1，半区 0/-1，2000 次配对 bootstrap 95% 区间 -7 至 +5 包；相对 LoRa R69 适配改对 33、改错 11，净 +22。WiSig 低城区相对 R17 改对 1、改错 1，净 0，半区 +1/-1，区间 -3 至 +3 包；相对 DURA 改对 23、改错 13，净 +10，区间 -2 至 +21 包。LoRa clean 相对各对照净 0；WiSig clean 相对 DURA 改对 0、改错 2，净 -2，区间 -5 至 0 包，达到筛查容忍下限。

LoRa 低城区 TX 2 为 17/22，实增益为 14/22；TX 9 为 16/27，实增益为 18/27。WiSig 低城区三个日期候选分别为 62/81、52/81、68/97，R17 为 62/81、51/81、69/97。完整逐 TX、日期及各对照配对结果见 `E:/type10-7/local_artifacts/20261129-phase1-shared-physicalrank-target-pilot-s2026112957-r01/score-local/{lora,wisig}/target-score.json`。单接收机筛查无法确认跨接收机泛化。

本面板与 WiSig 历史真值文件已曝光；预留复核、七景全接收机正式测试及独立正式评分尚未完成，完整部署参数及实测时延待测。

## 交接

两侧未晋级；保留负结果，不启动本版权重的完整矩阵，下一假设另行登记。
