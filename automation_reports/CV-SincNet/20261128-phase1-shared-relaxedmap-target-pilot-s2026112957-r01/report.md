# 共同逐包门控 MAP 松弛恢复目标小规模测试

- run_id：`20261128-phase1-shared-relaxedmap-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧目标预测与独立评分完成；两数据集均未通过筛查。

## 目的与对照

固定源 U 第 1000 步权重后，在历史预测池之外固定目标包进行 clean 和低城区配对测试。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 测试接力控制器 PID 44788，代码 `7370747014ac8d60a90ee37bedd853149682154e`，单归档传输 VERIFIED、远端编译 PASS，独立只读审查未发现 P0/P1。两侧合法源 U 第 1000 步冻结后均在 GPU 6 完成目标预测，真实 checkpoint 无查询 smoke 通过；两数据集 clean／低城区五路预测全部固定后连接真值，WiSig 在 N607 CPU 独立评分、LoRa 在本机独立连接官方真值。

## 结果与覆盖

正确包数依次为直通、R17、实增益、DURA 对照和共同候选。LoRa 对照是该数据集源训练的 R69 架构适配，WiSig 使用原固定 DURA v1。

| 数据集、接收机 | 包数 | clean | 低城区 |
| --- | ---: | --- | --- |
| LoRa b200_2 | 200 | 200 / 200 / 200 / 200 / 200 | 103 / 53 / 112 / 103 / 113 |
| WiSig 1-1 | 259 | 210 / 210 / 207 / 209 / 210 | 137 / 173 / 133 / 173 / 177 |

LoRa 低城区相对实增益改对 5、改错 4、净 +1 包，配对 bootstrap 95% 区间 -5 至 +7，固定两半区 0、+1。WiSig 相对 R17 改对 8、改错 4、净 +4，区间 -3 至 +11、半区 +1、+3；相对 DURA v1 改对 26、改错 22、净 +4，区间 -10 至 +17、半区 +2、+2。WiSig clean 相对 DURA 改对 1、改错 0、净 +1。两侧低城区相对全部可用对照每半区净增至少 2 的预登记门槛均未通过，本版不进入完整正式测试。

LoRa TX0 候选 13/28、实增益 14/28，TX8 为 17/24、18/24；WiSig TX2 候选 41/49、DURA 43/49，TX4 为 44/49、48/49。WiSig 三日期低城区候选分别 56/81、50/81、71/97，DURA 为 58/81、46/81、69/97；LoRa 子集为单次采集。完整逐 TX/day、各对照配对数据和原始预测位于 `E:/type10-7/local_artifacts/20261128-phase1-shared-relaxedmap-target-pilot-s2026112957-r01/score-local/{lora,wisig}`。N607 state 显示 LoRa 待本机评分，LoRa 实际已独立评分并保存。

固定 LoRa b200_2 位置 600..799；WiSig 在 126000 个 cross_rx 位置中排除前四个预测池后等距选取 2000 个，仅评分预定 RX0/1-1。两侧位置与本任务先前 pilot 不重叠。低城区对每个可用对照的两个固定半区须各净增至少 2 包，clean 对每个对照净损失至多 2 包；报告配对改对／改错、区间和逐 TX/day。历史 Full/Main、WiSig 真值文件与先前目标结果已曝光，当前为开发测试；全部 pilot 预测位置从后续预留验收中排除。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

本版不晋级正式测试；保留全部权重、预测、负结果与历史曝光。后续预留验收排除 LoRa 0..799、WiSig 前五组预测池；两侧完整七景／全部 RX、正式独立评分、端到端时延以及原固定 WiSig DURA 在 LoRa 契约的匹配对照仍待完成。
