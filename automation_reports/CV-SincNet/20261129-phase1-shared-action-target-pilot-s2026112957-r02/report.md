# 共同信道估计与实增益目标筛查

- run_id：`20261129-phase1-shared-action-target-pilot-s2026112957-r02`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧预测全部固定并独立评分，均未通过筛查；未启动正式全景测试。

## 目的与对照

冻结各自的第 1000 步结果，复用已曝光 clean 与低城区同包目标测试。

N607 控制器 PID 300681；发布 commit `1aee628abf2a62a26479b9879ccb159c23811566`，归档传输 VERIFIED、远端编译 PASS。LoRa b200_2 位置 200..399、WiSig RX0/1-1 对应之前 fullfusion 已曝光位置；全部预测固定后才独立评分。低城区每半区相对所有可用对照净增至少 2 包、clean 净损失至多 2 包；此已曝光筛查通过后还须独立预留样本复核。

同包正确数如下；LoRa R69 是使用该数据集源训练的适配版本，WiSig 则为固定 DURA v1。

| 数据集、视图 | 输入直通 | R17 | 实增益 | DURA / LoRa R69 适配 | 共同候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa clean，200 包 | 200 | 200 | 200 | 200 | 200 |
| LoRa 低城区，200 包 | 91 | 51 | 118 | 95 | 115 |
| WiSig clean，259 包 | 226 | 226 | 218 | 227 | 222 |
| WiSig 低城区，259 包 | 139 | 182 | 116 | 172 | 179 |

LoRa 低城区相对实增益改对 5、改错 8、净 -3，两个半区 0/-3，95% 配对区间 -10 至 +4 包；clean 与对照持平。WiSig 低城区相对 R17 改对 12、改错 15、净 -3，半区 +2/-5，区间约 -13 至 +7；相对 DURA 改对 26、改错 19、净 +7，半区 +4/+3，区间 -7 至 +19。WiSig clean 相对 DURA 改对 0、改错 5、净 -5，区间 -10 至 -1，超过预登记 clean 净损失 2 包上限。

LoRa 低城区 TX 9 为 15/27、实增益 18/27，TX 8 为 20/26、实增益 22/26；WiSig clean TX 2 为 34/49、DURA 38/49。WiSig 低城区按日期候选为 61/81、52/81、66/97，R17 为 62/81、51/81、69/97；LoRa 仅有单次采集。逐 TX/day 和全部配对结果保存于 `E:/type10-7/local_artifacts/20261129-phase1-shared-action-target-pilot-s2026112957-r02/score-local/{lora,wisig}/target-score.json`。这些样本及历史测试结果已曝光，本结果属于单 RX 两景开发筛查，六景、全接收机和端到端时延仍待合格候选。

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
