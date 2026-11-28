# 2000 步 clean 教师共同恢复目标筛查

- run_id：`20261129-phase1-shared-cleanlong-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧预测固定并独立评分，低城区筛查均未通过；未启动正式全景测试。

## 目的与对照

固定各自 2000 步终点，复用已曝光 low-urban 和 clean 同包目标筛查。

N607 控制器 PID 395272，等待源权重固定后预测；归档传输 VERIFIED、远端编译 PASS。LoRa b200_2 200..399 与 WiSig RX0/1-1 使用此前已曝光 fullfusion 同包，目标预测固定后独立评分；每半区低城区相对所有可用对照净增至少 2 包、clean 净损失最多 2 包。通过后需在预留样本独立复核。

同包正确数如下；LoRa R69 为该数据集源训练适配，WiSig 为固定 DURA v1。

| 数据集、视图 | 输入直通 | R17 | 实增益 | DURA / LoRa R69 适配 | 共同候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa clean，200 包 | 200 | 200 | 200 | 200 | 200 |
| LoRa 低城区，200 包 | 91 | 51 | 118 | 95 | 114 |
| WiSig clean，259 包 | 226 | 226 | 218 | 227 | 226 |
| WiSig 低城区，259 包 | 139 | 182 | 116 | 172 | 176 |

LoRa 低城区相对实增益改对 6、改错 10、净 -4，半区 -1/-3，95% 配对区间 -12 至 +3 包；clean 与各对照持平。WiSig 低城区相对 R17 改对 13、改错 19、净 -6，半区 0/-6，区间 -17 至 +5；相对 DURA 改对 26、改错 22、净 +4，半区 +2/+2，区间 -10 至 +17。WiSig clean 相对 DURA 改对 1、改错 2、净 -1，区间 -4 至 +2，满足筛查保持上限。两侧困难场景均未通过。

LoRa 低城区 TX 9 候选 15/27、实增益 18/27，TX 8 候选 20/26、实增益 22/26；WiSig TX 2 候选 37/49、R17 43/49。WiSig 按日期候选为 61/81、48/81、67/97，R17 为 62/81、51/81、69/97；LoRa 仅有单次采集。逐 TX/day 和全部对照配对结果位于 `E:/type10-7/local_artifacts/20261129-phase1-shared-cleanlong-target-pilot-s2026112957-r01/score-local/{lora,wisig}/target-score.json`。本结果为已曝光单 RX 两景开发测试，六景、全 RX 及端到端时延仍待后续合格候选。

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
