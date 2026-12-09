# 地面全波形重建的冻结默认头验证

[登记](experiment.json) · [状态](events.jsonl)

每侧300个合法源V物理包，五个接收机均衡。两侧各完成同包clean和六practical。推理使用四个各自从零训练的冻结恢复器与固定默认分类头，LoRa结果由r03读取，WiSig结果由r04读取。GPU冻结全部预测后，独立CPU评分器读取标签。

| 方法 | WiSig Tri-SIG-TIME SSL F0 | LoRa W24 E104 |
| --- | ---: | ---: |
| raw | 1516/1800 | 1353/1800 |
| front_only | 1505/1800 | 1360/1800 |
| linear_map | 1513/1800 | 1348/1800 |
| time_frequency | 1495/1800 | 744/1800 |
| attention | 1497/1800 | 620/1800 |
| unrolled | 1480/1800 | 607/1800 |
| flow | 1489/1800 | 317/1800 |

Clean各方式分别298/300和297/300。LoRa时频残差相对仅前端 −34.22 个百分点，配对区间 −37.22 至 −31.06 个百分点。WiSig四种全波形重建也无相对raw的稳定增益。全波形重建候选不晋级。下一实验以原接收作用之后、附加扰动之前的 z 为目标，在原600包R98面板的严格补集评估。

[WiSig 评分 JSON](/E:/type10-7/local_artifacts/20261210-phase1-conditioned-iq-recovery-source-v-lora-wisig-s2026121093-r04/wisig-id-score.json) · [LoRa 评分 JSON](/E:/type10-7/local_artifacts/20261210-phase1-conditioned-iq-recovery-source-v-lora-wisig-s2026121093-r03/lora-id-score.json)
