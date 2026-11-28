# 共同逐频 MAP 原生幅度锚点目标小规模测试

- run_id：`20261128-phase1-shared-nativeanchor-target-pilot-s2026112957-r01`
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

N607 接力控制器 PID 95487，代码 `284e9b8fa40bbc630af09296d20d132c7d1ec689`，单归档传输 VERIFIED、远端编译 PASS，独立只读审查未发现 P0/P1。两侧源 U 第 1000 步冻结后均在 GPU 6 完成目标预测，真实 checkpoint 无查询 smoke 通过；两数据集 clean／低城区五路预测全部固定后连接真值，WiSig 在 N607 CPU 独立评分、LoRa 在本机独立连接官方真值。

## 结果与覆盖

正确包数依次为直通、R17、实增益、DURA 对照、共同候选。LoRa 对照是本数据集源训练的 R69 架构适配，WiSig 为原固定 DURA v1。

| 数据集、接收机 | 包数 | clean | 低城区 |
| --- | ---: | --- | --- |
| LoRa b200_2 | 200 | 200 / 200 / 200 / 200 / 200 | 85 / 42 / 109 / 81 / 109 |
| WiSig 1-1 | 259 | 221 / 221 / 216 / 219 / 220 | 133 / 180 / 110 / 176 / 186 |

LoRa 低城区相对实增益改对 6、改错 6、净 0，配对 bootstrap 95% 区间 -7 至 +7 包，固定半区 +3、-3。WiSig 相对 R17 改对 9、改错 3、净 +6，区间 0 至 +13、半区 +5、+1；相对 DURA v1 改对 28、改错 18、净 +10，区间 -3 至 +23、半区 +6、+4。WiSig clean 相对 R17 净 -1，对 DURA 净 +1。两侧低城区均未满足对全部可用对照的两个半区各净增至少 2 的预登记门槛，本版不进入完整正式测试。

LoRa TX6 候选 14/19、实增益 16/19，TX1 为 10/21、7/21；WiSig TX2 候选 42/49、DURA 43/49，TX4 为 47/49、48/49。WiSig 三日期低城区候选分别 59/81、56/81、71/97，DURA 为 61/81、47/81、68/97；LoRa 子集为单次采集。完整逐 TX/day、各对照配对数据和原始预测位于 `E:/type10-7/local_artifacts/20261128-phase1-shared-nativeanchor-target-pilot-s2026112957-r01/score-local/{lora,wisig}`。N607 state 显示 LoRa 待本机评分，LoRa 实际已独立评分并保存。

固定 LoRa b200_2 位置 1000..1199；WiSig 在 126000 个 cross_rx 位置中排除前六个预测池后等距选取 2000 个，仅评分预定 RX0/1-1。两侧与此前本任务 pilot 不重叠。低城区相对每个可用对照两个固定半区须各净增至少 2 包，clean 相对每个对照净损失至多 2 包；报告配对改对／改错、区间及逐 TX/day。历史 Full/Main、WiSig 真值文件与先前目标结果已曝光，当前为开发测试；全部 pilot 预测位置从后续预留验收排除。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

本版不晋级正式测试，保留权重、预测与结果。后续预留验收排除 LoRa 0..1199 和 WiSig 前七组预测池；两侧完整七景／全部 RX、正式独立评分、端到端时延及原固定 WiSig DURA 在 LoRa 契约的匹配对照仍待完成。
