# 四路逐包置信度共同恢复目标筛查

- run_id：`20261129-phase1-shared-multiguard-target-pilot-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧预测冻结并独立评分，均未通过筛查；保留负结果，不进入完整矩阵。

## 目的与对照

固定 1000 步权重，逐包从 R17、实增益、输入和共同恢复 IQ 中选择，再做目标筛查。

N607 控制器 PID 773317；归档传输 VERIFIED、远端编译 PASS。每个当前包用同一冻结默认头比较原 R17、原实增益、输入和共同恢复 IQ 的最大 softmax 置信度，平分按上述顺序选，所选实际 IQ 再经同一默认头识别。相对一次恢复加一次识别，增加四次识别器前向及多路恢复计算；实际时延待量化。LoRa b200_2 200..399 和 WiSig RX0/1-1 为已曝光 fullfusion 开发同包；预测全部固定后独立评分。低城区两半区各相对每个可用对照净增至少 2 包，clean 净损失最多 2 包；通过后须在预留样本独立复核。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧预测均完成后再连接真值，评分产物为 `E:/type10-7/local_artifacts/20261129-phase1-shared-multiguard-target-pilot-s2026112957-r01/score-local/{lora,wisig}/target-score.json`。表中顺序为输入、R17、实增益、DURA、四路选择；LoRa 的 DURA 栏是独立源训练的 R69 适配，原 DURA v1 权重在 LoRa 契约下未获核实。

| 数据集／视图 | 输入 | R17 | 实增益 | DURA／适配 | 新方法 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa clean，n=200 | 200 | 200 | 200 | 200 | 200 |
| LoRa 低城区，n=200 | 91 | 51 | 118 | 95 | 92 |
| WiSig clean，n=259 | 226 | 226 | 218 | 227 | 223 |
| WiSig 低城区，n=259 | 139 | 182 | 116 | 172 | 184 |

LoRa 低城区相对实增益改对 16、改错 42，净 -26，固定半区 -12/-14，2000 次配对 bootstrap 95% 区间为 -40 至 -12 包；相对 LoRa R69 适配净 -3 包。clean 相对各对照净变化均为 0。WiSig 低城区相对 R17 改对 8、改错 6，净 +2，半区 +6/-4，区间 -5 至约 +9 包；相对 DURA 改对 29、改错 17，净 +12，区间 -2 至 +25 包。WiSig clean 相对 DURA 改对 1、改错 5，净 -4，区间 -9 至 0 包，未通过预登记的净损失最多 2 包要求。

LoRa 低城区 TX 8 新方法 14/26、实增益 22/26；TX 9 为 9/27、18/27。WiSig 低城区三日新方法分别为 62/81、56/81、66/97，R17 为 62/81、51/81、69/97；clean 的 2021-03-15 为 65/81，DURA 为 69/81。完整逐 TX、日期和各对照配对结果保存在评分 JSON。单接收机筛查不足以判断逐接收机泛化。

LoRa b200_2 的 200..399 位置与 WiSig 1-1 的 259 个包属于已曝光研发面板；WiSig 曾对 2000 包预测，历史 Main 和真值文件亦曾曝光，后续独立验收须排除已用物理位置。尚未完成未曝光复核、七景全接收机正式测试及独立正式评分；未测实测端到端时延。

## 交接

目标筛查未通过，分析四路最大 softmax 在跨恢复路线上的置信度不可直接比较以及 clean 损伤，下一候选须另行预登记并保留这些结果；不得以本面板冒充独立验收。
