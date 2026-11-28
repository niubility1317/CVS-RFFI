# 共同归一频率尺度 MAP 的已曝光目标筛查

- run_id：`20261128-phase1-shared-scaledfrequency-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧已曝光目标预测与独立评分完成，均未通过筛查。

## 目的与对照

固定源 U 第 1000 步权重后，复用完整融合法曾预测的同包开发样本进行 clean 与低城区配对测试。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 控制器 PID 120407，代码 `eb8dd1b4ead9dfbe2c547605b4ecbdf71e2afbf1`，单归档传输 VERIFIED、远端编译 PASS，独立只读审查未发现 P0/P1。两侧固定源 U 第 1000 步后均在 GPU 6 完成目标预测，真实 checkpoint 无查询 smoke 通过；两数据集 clean／低城区五路预测全部固定后连接真值，WiSig 在 N607 CPU 独立评分、LoRa 在本机独立连接官方真值。

## 结果与覆盖

正确包数依次为直通、R17、实增益、DURA 对照、共同候选。LoRa 对照是本数据集源训练的 R69 架构适配，WiSig 为原固定 DURA v1。

| 数据集、接收机 | 包数 | clean | 低城区 |
| --- | ---: | --- | --- |
| LoRa b200_2 | 200 | 200 / 200 / 200 / 200 / 200 | 91 / 51 / 118 / 95 / 116 |
| WiSig 1-1 | 259 | 226 / 226 / 218 / 227 / 227 | 139 / 182 / 116 / 172 / 180 |

LoRa 低城区相对实增益改对 6、改错 8、净 -2，配对 bootstrap 95% 区间 -9 至 +5 包，固定半区 0、-2。WiSig 相对 R17 改对 6、改错 8、净 -2，区间 -9 至 +5、半区 +4、-6；相对 DURA v1 改对 23、改错 15、净 +8，区间 -4 至 +19、半区 +6、+2。WiSig clean 相对 DURA 改对 1、改错 1、净 0。两侧均未满足相对所有可用对照每半区净增至少 2 的门槛，本版不晋级。

LoRa TX8 候选 20/26、实增益 22/26，TX9 为 16/27、18/27；WiSig TX2 候选 42/49、DURA 45/49、R17 43/49。WiSig 三日期低城区候选分别 61/81、50/81、69/97，DURA 为 60/81、44/81、68/97；LoRa 子集为单次采集。完整逐 TX/day、各对照配对数据和原始预测位于 `E:/type10-7/local_artifacts/20261128-phase1-shared-scaledfrequency-target-pilot-s2026112957-r01/score-local/{lora,wisig}`。N607 state 显示 LoRa 待本机评分，实际 LoRa 已独立评分并保存。

本轮有意复用完整融合版已预测并评分的 LoRa b200_2 位置 200..399，以及同一组 WiSig 2000 个 cross_rx 位置中的预定 RX0/1-1，以保留未使用物理样本。上述样本、得分和历史 Full/Main、WiSig 真值文件在本设计前已曝光，本轮属于开发测试。低城区相对每个可用对照的两个固定半区须各净增至少 2 包，clean 相对每个对照净损失至多 2 包；报告配对改对／改错、区间及逐 TX/day。如在该已曝光样本通过，还须先用独立预留样本复核，再考虑完整正式测试。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

本版不晋级；保留权重、预测及负结果。两侧完整七景／全部 RX、正式独立评分、端到端时延及原固定 WiSig DURA 在 LoRa 契约的匹配对照仍待完成。正式验收排除所有已曝光 pilot 物理位置。
