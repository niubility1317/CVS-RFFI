# 共同直接 MAP 恢复目标域小规模测试

- run_id：`20261128-phase1-shared-directmap-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两数据集目标预测和独立评分完成，两侧均未通过筛查。

## 目的与对照

固定源 U 第 1000 步权重后，在此前预测池之外固定目标包做 clean 和低城区配对测试。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 接力控制器 PID 17181，代码 `047382821fc703138581e530d5bf408b762cabca`，单归档传输 VERIFIED、远端编译 PASS，独立只读审查未发现 P0/P1。两侧源 U 第 1000 步冻结后自动使用 GPU 6 完成目标预测，各侧真实 checkpoint 无查询 smoke 通过；两数据集 clean／低城区五路预测全部冻结后连接真值，WiSig 由 CPU 独立评分、LoRa 在本机独立连接官方真值。

## 结果与覆盖

正确包数依次为直通、R17、实增益、DURA 对照和共同候选。LoRa 的 DURA 对照为该数据集源训练的 R69 架构适配，WiSig 为原固定 DURA v1。

| 数据集、接收机 | 包数 | clean | 低城区 |
| --- | ---: | --- | --- |
| LoRa b200_2 | 200 | 200 / 200 / 200 / 200 / 200 | 102 / 53 / 134 / 105 / 103 |
| WiSig 1-1 | 259 | 213 / 214 / 211 / 215 / 214 | 127 / 178 / 121 / 174 / 179 |

LoRa 低城区相对实增益改对 5、改错 36、净 -31 包，配对 bootstrap 95% 区间 -43 至 -19 包，固定半区 -18、-13。WiSig 相对 R17 改对 9、改错 8、净 +1，区间 -7 至 +9、半区 0、+1；相对 DURA v1 改对 22、改错 17、净 +5，区间 -7 至 +17、半区 0、+5。WiSig clean 相对 DURA 改对 1、改错 2、净 -1，区间 -5 至 +2。两侧低城区均未达到对全部可用对照每半区净增至少 2 的预登记门槛，故本版不进入完整正式测试。

LoRa TX7 低城区候选 11/24、实增益 18/24，TX0 为 2/13、7/13，TX9 为 12/20、17/20；WiSig TX1 候选 6/48、DURA 8/48，TX4 为 44/49、46/49。WiSig 三日期低城区候选分别 63/81、47/81、69/97，DURA 为 66/81、47/81、61/97；LoRa 样本为单次采集。完整逐 TX/day、所有对照配对区间和原始预测在 `E:/type10-7/local_artifacts/20261128-phase1-shared-directmap-target-pilot-s2026112957-r01/score-local/{lora,wisig}`。N607 state 仍显示 LoRa 待本机评分，LoRa 实际已独立评分并保存。

固定 LoRa b200_2 物理位置 400..599；WiSig 在 126000 个 cross_rx 物理位置中排除前三组已预测位置，再均匀取 2000 个并仅评分预定 RX0/1-1。两侧与本任务历史 pilot 预测池不重叠。每侧低城区相对每个可用对照两个固定半区均净增至少 2 包，clean 相对每个对照净损失至多 2 包才晋级；报告同包改对／改错、配对区间及逐 TX/day。先前目标结果、历史 Full/Main 和 WiSig 真值文件已曝光，此次是开发测试，不声称独立盲测。所有 pilot 预测位置从后续预留验收排除。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

保留完整失败结果及权重；本版不晋级。历史 Full/Main 与本任务 pilot 的目标曝光须在后续研发和验收披露，所有四轮 WiSig 预测池及 LoRa 0..599 从后续预留验收排除。缺少原固定 WiSig DURA 在 LoRa 契约的匹配对照，以及两数据集完整七景、全部 RX 与正式独立评分。
