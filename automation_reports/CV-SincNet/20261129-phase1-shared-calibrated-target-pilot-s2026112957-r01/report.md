# 源教师校准共同恢复目标筛查

- run_id：`20261129-phase1-shared-calibrated-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧预测冻结并独立评分，均未通过预登记筛查。

## 目的与对照

预登记：固定各侧末步可靠度网络，用当前包的四路冻结默认头输出计算可靠度，选实际 IQ 后重新识别；ties 次序输入、R17、实增益、融合。相对单次识别额外四次默认头前向，另有多分支恢复成本，实际时延待测。LoRa b200_2 固定 200..399 共 200 包，WiSig 1-1 为既有 2000 包预测池中 259 包；均属已曝光研发面板。clean 和 low urban 对照直通、R17、合法实增益及 DURA／LoRa 独立适配；所有预测冻结后独立评分。低城区相对每个对照两半区各净增至少 2 包，clean 对每个对照净损失最多 2 包，才进入另行登记的预留样本复核。GPU 3、6 各须至少 8192 MiB 可用；技术停止规则见 experiment.json。源码 commit `183be973173d8bec43c7f24dd6958608b21bc720`。

冻结源校准可靠度网络，对同一测试包选择输入、R17、实增益或相位对齐融合，再筛查。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

N607 归档传输 VERIFIED、远端编译 PASS；控制器 PID 831511、WiSig 预测 worker 836224/GPU 3、LoRa 预测 worker 844450/GPU 3，真实 checkpoint smoke 均通过，两景预测已冻结并评分。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧预测均冻结后独立评分，均未通过困难场景的预登记半区门槛。表内数值为正确包数；LoRa 的 R69 列为源训练的 LoRa 结构适配，WiSig 为原 DURA v1。

| 数据集／视图 | 输入 | R17 | 实增益 | DURA／适配 | 校准候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa clean，n=200 | 200 | 200 | 200 | 200 | 200 |
| LoRa 低城区，n=200 | 91 | 51 | 118 | 95 | 118 |
| WiSig clean，n=259 | 226 | 226 | 218 | 227 | 225 |
| WiSig 低城区，n=259 | 139 | 182 | 116 | 172 | 182 |

LoRa 低城区相对实增益改对 6、改错 6，净 0，半区 0/0，2000 次配对 bootstrap 95% 区间约 -7 至 +6 包；相对 R69 适配改对 35、改错 12，净 +23。WiSig 低城区相对 R17 改对 2、改错 2，净 0，半区 +1/-1，区间 -4 至 +4 包；相对 DURA 改对 24、改错 14，净 +10，区间 -3 至 +22 包。LoRa clean 相对各对照净变化均 0；WiSig clean 相对 DURA 改对 0、改错 2，净 -2，达到容忍下限，区间 -5 至 0 包。

LoRa 低城区 TX 8 为 21/26，实增益为 22/26；TX 9 为 16/27，实增益为 18/27。WiSig 低城区三个日期候选分别为 62/81、53/81、67/97，R17 为 62/81、51/81、69/97。其 clean 的 2021-03-15 为 67/81，DURA 为 69/81。完整逐 TX、日期及各对照配对结果保存在 `E:/type10-7/local_artifacts/20261129-phase1-shared-calibrated-target-pilot-s2026112957-r01/score-local/{lora,wisig}/target-score.json`；单接收机不足以判断接收机泛化。

筛查面板已被反复用于研发；WiSig 真值文件和历史 Main 也曾曝光。未开展预留样本复核和完整七景全接收机正式测试，最终目标尚未达成。推理时延及完整部署模型参数待测。

## 交接

两侧均未晋级，不启动本版权重的完整矩阵；保留负结果，并另行登记下一项可证伪假设。
