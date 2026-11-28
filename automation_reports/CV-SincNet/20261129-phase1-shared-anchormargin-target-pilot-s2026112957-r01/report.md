# 源教师锚点间隔共同恢复目标筛查

- run_id：`20261129-phase1-shared-anchormargin-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧预测固定并独立评分，困难场景均未通过；未启动正式全景测试。

## 目的与对照

固定 1000 步，复用已曝光 clean 和低城区目标同包筛查。

N607 控制器 PID 664058；归档传输 VERIFIED、远端编译 PASS。LoRa b200_2 200..399 与 WiSig RX0/1-1 均为已曝光 fullfusion 开发样本，全部预测冻结后独立评分。低城区两半区各相对每个可用对照净增至少 2 包，clean 净损失最多 2 包；通过后须在预留样本独立复核。

同包正确数如下；LoRa R69 为该数据集源训练适配，WiSig 为固定 DURA v1。

| 数据集、视图 | 输入直通 | R17 | 实增益 | DURA / LoRa R69 适配 | 共同候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa clean，200 包 | 200 | 200 | 200 | 200 | 200 |
| LoRa 低城区，200 包 | 91 | 51 | 118 | 95 | 117 |
| WiSig clean，259 包 | 226 | 226 | 218 | 227 | 228 |
| WiSig 低城区，259 包 | 139 | 182 | 116 | 172 | 180 |

LoRa 低城区相对实增益改对 3、改错 4、净 -1，半区 0/-1，95% 配对区间 -6 至 +4 包；clean 与对照持平。WiSig 低城区相对 R17 改对 7、改错 9、净 -2，半区 -1/-1，区间 -10 至 +6；相对 DURA 改对 23、改错 15、净 +8，半区 +1/+7，区间 -4 至 +20。WiSig clean 相对 DURA 改对 2、改错 1、净 +1，区间 -2 至 +4，满足保持要求；两侧困难场景均未通过。

LoRa 低城区 TX 1 候选 6/15、实增益 8/15，TX 8 候选 21/26、实增益 22/26；WiSig TX 5 候选 35/48、R17 37/48。WiSig 三日期候选为 62/81、52/81、66/97，R17 为 62/81、51/81、69/97；LoRa 仅有单次采集。完整逐 TX/day 与全部配对结果位于 `E:/type10-7/local_artifacts/20261129-phase1-shared-anchormargin-target-pilot-s2026112957-r01/score-local/{lora,wisig}/target-score.json`。该结果属于已曝光单 RX 两景开发筛查，六景、全 RX 和端到端时延仍待后续合格候选。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
