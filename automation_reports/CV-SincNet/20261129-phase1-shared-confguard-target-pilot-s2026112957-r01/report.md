# 逐包置信度回退共同恢复目标筛查

- run_id：`20261129-phase1-shared-confguard-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧预测固定并独立评分，困难场景筛查均未通过；未启动正式全景测试。

## 目的与对照

固定 1000 步权重，逐包以冻结默认头置信度选择恢复 IQ 或固定专家 IQ，再进行目标筛查。

N607 控制器 PID 716844；归档传输 VERIFIED、远端编译 PASS。每包用同一冻结默认头分别计算原专家和恢复信号的 softmax 最大置信度，恢复更高时选恢复 IQ，否则选原专家 IQ，再用同一头对所选 IQ 识别；无需拟合阈值，额外两次识别器前向，实测时延待量化。LoRa 锚点为其原始实增益专家，WiSig 锚点为原 R17；各自选择规则与权重均在目标预测前固定。LoRa b200_2 200..399 和 WiSig RX0/1-1 为已曝光 fullfusion 开发同包；全部预测固定后独立评分，低城区两半区各相对每个可用对照净增至少 2 包，clean 净损失最多 2 包；通过后须在预留样本独立复核。

同包正确数如下；LoRa R69 为该数据集源训练适配，WiSig 为固定 DURA v1。

| 数据集、视图 | 输入直通 | R17 | 实增益 | DURA / LoRa R69 适配 | 共同候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa clean，200 包 | 200 | 200 | 200 | 200 | 200 |
| LoRa 低城区，200 包 | 91 | 51 | 118 | 95 | 115 |
| WiSig clean，259 包 | 226 | 226 | 218 | 227 | 227 |
| WiSig 低城区，259 包 | 139 | 182 | 116 | 172 | 185 |

LoRa 低城区相对实增益改对 1、改错 4、净 -3，两半区 -2/-1，95% 配对区间 -8 至 +1 包；clean 与对照持平。WiSig 低城区相对 R17 改对 6、改错 3、净 +3，两半区 +3/0，区间 -3 至 +9；相对 DURA 改对 26、改错 13、净 +13，两半区 +5/+8，区间 +1 至 +25。WiSig clean 相对 DURA 改对 1、改错 1、净 0，区间 -3 至 +3；两侧 clean 保持，但困难场景均未通过所有对照的半区门槛。

LoRa 低城区 TX 1 候选 6/15、实增益 8/15，TX 9 候选 17/27、实增益 18/27；WiSig TX 4 候选 44/49、R17 45/49。WiSig 三日期候选为 63/81、51/81、71/97，R17 为 62/81、51/81、69/97；LoRa 仅有单次采集。完整逐 TX/day 和配对结果位于 `E:/type10-7/local_artifacts/20261129-phase1-shared-confguard-target-pilot-s2026112957-r01/score-local/{lora,wisig}/target-score.json`。该结果为已曝光单 RX 两景开发筛查，六景、全 RX 和实际端到端时延仍待合格候选。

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
