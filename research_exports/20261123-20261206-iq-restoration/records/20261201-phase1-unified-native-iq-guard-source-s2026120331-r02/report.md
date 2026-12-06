# 仅凭原生接收 IQ 的困难修正保护

- run_id：`20261201-phase1-unified-native-iq-guard-source-s2026120331-r02`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

先用冻结合法源 U 的 received IQ 求物理质量分位数，在登记源 V 上用六条固定规则选当前包两条已冻结判决中的一路。两侧矩阵冻结后独立真值。零训练、零模型重跑、零目标访问。 r02 只修复 NumPy 内存映射数组转 Torch 张量的兼容问题，保持原矩阵。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

独立源 V 结果与复跑状态见下节。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

本轮已完成。未获得通过全部源域晋级条件的共同候选。

## 接收 IQ 保护的独立源域结果

在原困难样本版的 1,200 个 LoRa 和 1,800 个 WiSig 源 V 物理包上，复用已冻结的固定强分支与困难修正判决。每个包只从原生接收 IQ 计算局部相干性、八段功率峰均比和谱平坦度。各数据集从此前固定的 2,560 个合法源 U 接收 IQ 提取相同指标并确定分位数。收集阈值不读取源 U 标签，六条规则均保持原模型权重。两侧所有规则判决冻结后，独立 CPU 评分器才读取源 V 真值。原生接口为 LoRa `complex64 [B,8192]` 和 WiSig `float32 [B,2,256]`（I、Q）。

表内数字为相对固定完整强分支的同包净纠错条数。

| 保护规则 | LoRa Clean | LoRa 六景 | LoRa 低城区 | WiSig Clean | WiSig 六景 | WiSig 低城区 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 困难修正全部启用 | +3 | +5 | −1 | 0 | +5 | 0 |
| 高相干 | +3 | +3 | +1 | 0 | +7 | −1 |
| 低相干 | 0 | +2 | −2 | 0 | −2 | +1 |
| 分段功率均匀 | +3 | −4 | −3 | 0 | −1 | 0 |
| 谱平坦度 Q25–Q75 | 0 | +3 | +1 | 0 | +7 | +1 |
| 三项处于 Q10–Q90 | 0 | +1 | −1 | 0 | +7 | +1 |
| 三项检查至少通过两项 | +3 | +2 | +1 | 0 | +5 | 0 |

谱平坦度规则仅在当前包的谱平坦度位于各自源 U 的第 25 至 75 百分位时采用困难修正。LoRa 六景从 22 改对／17 改错变为 9／6，净增 3 条。WiSig 从 42／37 变为 9／2，净增 7 条。保持两侧全部 Clean 正误，低城区各净增 1 条。最差 RX 降幅从 LoRa／WiSig 的 0.4167／0.5556 个百分点缩小到 0.0694／0 个百分点。最差 TX 降幅从 1.7544／3.7543 缩小到 0.4065／0 个百分点。

谱平坦度规则的六景配对区间为 LoRa −0.0556 至 +0.1528、WiSig 0.0000 至 +0.1481 个百分点。两侧都通过原三项点估计和分组退化检查，区间下限仍未大于零。六条预登记规则均未取得共同晋级资格。保护规则的选型只有本源 V 面板证据，未运行新一轮正式目标测试。

N607 仅使用 CPU，阈值计算与冻结预测用时 LoRa 8.48 秒、WiSig 0.86 秒。前一次运行在 LoRa 原生 IQ 的 NumPy 内存映射转 Torch 处终止，当时独立真值尚未读取。保留失败目录后，`r02` 使用原生字节缓冲恢复一致的数值和布局，完成相同矩阵及独立评分。未重新运行恢复器或识别器。[判决与分组摘要](artifact/analysis-evidence.json) · [LoRa 阈值](project:/local_artifacts/20261201-phase1-unified-native-iq-guard-source-s2026120331-r02/lora-thresholds.json) · [WiSig 阈值](project:/local_artifacts/20261201-phase1-unified-native-iq-guard-source-s2026120331-r02/wisig-thresholds.json) · [首次运行失败证据](project:/local_artifacts/20261201-phase1-unified-native-iq-guard-source-s2026120331-r01/failure.json)

另核对了既有合同的源 V 物理 ID 容量，LoRa 12,000 个、WiSig 27,000 个。本轮只评分 1,200／1,800 个。该核对只读取合同与物理 ID，未对扩大部分生成新预测或读取真值。[源 V 容量证据](project:/local_artifacts/20261201-phase1-unified-native-iq-guard-source-s2026120331-r02/source-pool-verification.json)
