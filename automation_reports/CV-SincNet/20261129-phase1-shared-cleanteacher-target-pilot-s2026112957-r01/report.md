# clean 教师一致性共同恢复目标筛查

- run_id：`20261129-phase1-shared-cleanteacher-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧预测已固定并独立评分；两侧低城区均未通过筛查，未启动正式全景测试。

## 目的与对照

各自固定 1000 步，复用已曝光 low-urban 和 clean 同包目标筛查。

N607 控制器 PID 348139，等待源 checkpoint 固定；传输 VERIFIED、远端编译 PASS。LoRa b200_2 位置 200..399、WiSig RX0/1-1 对应此前 fullfusion 已曝光位置，所有预测固定后独立评分。预先固定：低城区每半区相对每个可用对照净增至少 2 包，clean 相对每个对照净损失最多 2 包；通过后还须预留样本独立复核。

同包正确数如下；LoRa R69 为同数据集源训练适配，WiSig 为固定 DURA v1。

| 数据集、视图 | 输入直通 | R17 | 实增益 | DURA / LoRa R69 适配 | 共同候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa clean，200 包 | 200 | 200 | 200 | 200 | 200 |
| LoRa 低城区，200 包 | 91 | 51 | 118 | 95 | 117 |
| WiSig clean，259 包 | 226 | 226 | 218 | 227 | 225 |
| WiSig 低城区，259 包 | 139 | 182 | 116 | 172 | 176 |

LoRa 低城区相对实增益改对 4、改错 5、净 -1，两半区 0/-1，95% 配对区间 -7 至 +5 包；clean 与对照持平。WiSig 低城区相对 R17 改对 11、改错 17、净 -6，半区 +1/-7，区间 -16 至 +4；相对 DURA 改对 24、改错 20、净 +4，半区 +3/+1，区间 -9 至 +16。WiSig clean 相对 DURA 改对 0、改错 2，净 -2、区间 -5 至 0，达到预登记保持下限。此表现相较前一联合估计版 clean 222/259 有所改善，低城区相对 R17 仍为负收益，均为已曝光开发样本上的观察。

LoRa TX 1 低城区候选 6/15、实增益 8/15，TX 8 候选 20/26、实增益 22/26。WiSig 低城区 TX 5 候选 33/48、R17 37/48；三日期候选依次 59/81、52/81、65/97，R17 为 62/81、51/81、69/97。LoRa 仅有单次采集。全部对照逐 TX/day 和配对结果位于 `E:/type10-7/local_artifacts/20261129-phase1-shared-cleanteacher-target-pilot-s2026112957-r01/score-local/{lora,wisig}/target-score.json`。本结果为单 RX、两景且已曝光的开发筛查；六景、全接收机及推理时延仍待后续合格候选。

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
