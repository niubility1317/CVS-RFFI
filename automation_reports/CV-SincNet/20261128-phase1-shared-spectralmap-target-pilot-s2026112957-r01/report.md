# 共同逐频实增益 MAP 恢复目标小规模测试

- run_id：`20261128-phase1-shared-spectralmap-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧目标预测和独立评分完成，均未通过筛查。

## 目的与对照

固定源 U 第 1000 步权重后，在历史预测池之外固定目标包进行 clean 和低城区配对测试。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 控制器 PID 69874，代码 `6d819c6034936b51ebb4372ff019be50c9471c2e`，单归档传输 VERIFIED、远端编译 PASS，独立只读审查未发现 P0/P1。每侧源 U 第 1000 步冻结后均在 GPU 6 完成目标预测，真实 checkpoint 无查询 smoke 通过；两数据集 clean／低城区五路预测全部固定后连接真值，WiSig 在 N607 CPU 独立评分、LoRa 在本机独立连接官方真值。

## 结果与覆盖

正确包数依次为直通、R17、实增益、DURA 对照、共同候选。LoRa 对照为本数据集源训练的 R69 架构适配，WiSig 为原固定 DURA v1。

| 数据集、接收机 | 包数 | clean | 低城区 |
| --- | ---: | --- | --- |
| LoRa b200_2 | 200 | 200 / 200 / 200 / 200 / 200 | 83 / 49 / 123 / 87 / 118 |
| WiSig 1-1 | 259 | 215 / 215 / 206 / 217 / 217 | 135 / 186 / 108 / 176 / 191 |

LoRa 低城区相对实增益改对 5、改错 10、净 -5，配对 bootstrap 95% 区间 -13 至 +2 包，固定半区 -4、-1。WiSig 相对 R17 改对 9、改错 4、净 +5，区间 -2 至 +12、半区 +1、+4；相对 DURA v1 改对 27、改错 12、净 +15，区间 +3.975 至 +27、半区 +2、+13。WiSig clean 与 DURA 正确包集合一致，均 217/259。两数据集低城区相对全部可用对照每半区净增至少 2 的预登记门槛均未通过，本版不进入完整正式测试。

LoRa TX2 候选 11/20、实增益 14/20，TX5 为 7/17、10/17；WiSig TX4 候选 42/49、DURA 43/49、R17 42/49。WiSig 三日期低城区候选分别 63/81、59/81、69/97，DURA 为 61/81、51/81、64/97；LoRa 子集为单次采集。完整逐 TX/day、各对照配对数据和原始预测位于 `E:/type10-7/local_artifacts/20261128-phase1-shared-spectralmap-target-pilot-s2026112957-r01/score-local/{lora,wisig}`。N607 state 显示 LoRa 待本机评分，LoRa 实际已独立评分并保存。

固定 LoRa b200_2 位置 800..999；WiSig 在 126000 个 cross_rx 位置中排除前五个预测池后等距选取 2000 个，仅评分预定 RX0/1-1。两侧与此前本任务 pilot 不重叠。低城区相对每个可用对照两个固定半区须各净增至少 2 包，clean 相对每个对照净损失至多 2 包；报告配对改对／改错、区间和逐 TX/day。历史 Full/Main、WiSig 真值文件与先前目标结果已曝光，当前为开发测试；全部 pilot 预测位置从后续预留验收排除。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

本版不晋级正式测试；保留权重、预测与结果。后续预留验收排除 LoRa 0..999 和 WiSig 前六组预测池；两侧完整七景／全部 RX、正式独立评分、端到端时延及原固定 WiSig DURA 在 LoRa 契约的匹配对照仍待完成。
