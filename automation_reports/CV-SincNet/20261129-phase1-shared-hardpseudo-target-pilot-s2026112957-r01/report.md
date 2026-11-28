# 困难源伪标签共同 MAP 的已曝光目标筛查

- run_id：`20261129-phase1-shared-hardpseudo-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧预测冻结并独立评分，均未通过预登记筛查；未启动正式全景测试。

## 目的与对照

源 U 困难伪标签指导的三先验共同恢复固定 1000 步后，复用已曝光同包 clean 与低城区测试。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 控制器 PID 250212，代码 `89bcf575f375251110b7b92d359d7edbfe84499b`，单归档传输 VERIFIED、远端编译 PASS，独立只读审查未发现 P0/P1。两侧固定源 U 第 1000 步并保存三先验后在 GPU 4/6 显存足够时自动预测；两数据集 clean／低城区五路预测全部固定后连接真值，WiSig 在 N607 CPU 独立评分、LoRa 在本机独立连接官方真值。

## 结果与覆盖

所有数值为同包正确数，五路依次为输入直通、R17、实增益、DURA（LoRa 为源训练适配的 R69）、共同候选：

| 数据集、视图 | 输入直通 | R17 | 实增益 | DURA / LoRa R69 适配 | 候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa clean，200 包 | 200 | 200 | 200 | 200 | 200 |
| LoRa 低城区，200 包 | 91 | 51 | 118 | 95 | 115 |
| WiSig clean，259 包 | 226 | 226 | 218 | 227 | 227 |
| WiSig 低城区，259 包 | 139 | 182 | 116 | 172 | 179 |

LoRa 低城区相对实增益改对 5、改错 8、净 -3 包；固定两半分别 0/-3，配对 bootstrap 95% 区间 -10 至 +4 包。相对 LoRa R69 适配改对 40、改错 20、净 +20。WiSig 低城区相对 R17 改对 9、改错 12、净 -3，半区 -1/-2，区间 -12 至 +6；相对 DURA v1 改对 22、改错 15、净 +7，半区 +1/+6，区间 -5 至 +19。两侧 clean 均满足相对所有对照净损失至多 2 包的保持要求；WiSig 相对 DURA 的 clean 改对 1、改错 1。

LoRa b200_2 的 TX 8 低城区候选 20/26、实增益 22/26；WiSig 1-1 的 TX 4 候选 43/49、R17 45/49，TX 5 候选 35/48、R17 37/48。WiSig 三天候选分别 60/81、50/81、69/97，R17 为 62/81、51/81、69/97；LoRa 仅有单次采集。完整逐 TX/day、全部配对区间在 `E:/type10-7/local_artifacts/20261129-phase1-shared-hardpseudo-target-pilot-s2026112957-r01/score-local/{lora,wisig}/target-score.json`。两侧预测冻结后分别独立连接真值，远端状态 `TARGET_PREDICTIONS_FROZEN_WISIG_SCORED`；LoRa 在本机独立评分。此处是单 RX、两视图开发测试，不构成六景均值或正式验收。时延、全部 RX 和其余场景待通过筛查后测量。

有意复用完整融合版已预测并评分的 LoRa b200_2 位置 200..399，以及同一组 WiSig 2000 个 cross_rx 位置中的预定 RX0/1-1，以保留未使用物理样本。上述样本、得分、历史 Full/Main、WiSig 真值文件均在本设计前曝光，本轮属于开发测试。低城区相对每个可用对照两个固定半区须各净增至少 2 包，clean 相对每个对照净损失至多 2 包；报告配对改对／改错、区间及逐 TX/day。若通过该已曝光样本，须先用独立预留样本复核再考虑正式扩展。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
