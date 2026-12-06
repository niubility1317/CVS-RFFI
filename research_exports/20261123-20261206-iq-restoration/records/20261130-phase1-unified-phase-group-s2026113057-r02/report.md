# 统一恢复两臂显存授权启动和完整验证

- run_id：`20261130-phase1-unified-phase-group-s2026113057-r02`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED。两臂的训练、正式预测、独立评分及配对分析完成，性能均未达标。

## 目的与对照

r01 未启动训练。r02 按用户授权以显存启动，科学配方及评分矩阵沿用 r01。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

正式预测覆盖 LoRa 30,000 个物理包和 WiSig 168,000 个物理包，每包 clean 与六种 practical。两侧完成后各自独立连接真值。四个独立评分产物、两份直接配对产物、四个训练证明和两份时延产物均已复核，保留正式发布提交、物理样本覆盖和开发面板曝光说明。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 启动证据

四行训练已启动并通过真实源样本与真实波形参考的首步检查。反馈臂 LoRa／WiSig 在 GPU 3／5，末端臂在 7／6。

单归档传输 VERIFIED，远端编译 PASS。三条本机 LoRa CPU 评分等待器已核实在线。冻结前各评分端未读取真值。旧 r01 等待器已核实退出，原产物已保留。

[N607 启动读回](artifact/launch-readback.jsonl) · [本机评分等待器](artifact/local-readback.json) · [旧队列切换](project:/local_artifacts/unified-restoration-s2026113057/r01-retired-for-r02.json)

## 源权重冻结

四组均完成 9,000 步，训练产物对应同一发布提交和各自数据契约。每个恢复器有 3,835,088 个参数。四行记录的识别器、源 V、TX 真值和目标读取计数均为 0。

[四组冻结权重读回](artifact/training-frozen-readback.json)

## 单包测速

共享 RTX 3090 上，使用同一合法源包，每条路径预热 10 次、同步测量 100 次。

| 数据集 | 臂 | 恢复中位／P95 | 恢复和识别中位／P95 |
| --- | --- | ---: | ---: |
| lora | feedback | 68.99／93.13 ms | 102.55／128.87 ms |
| lora | terminal | 71.30／82.80 ms | 102.83／123.61 ms |
| wisig | feedback | 69.82／126.33 ms | 91.74／156.59 ms |
| wisig | terminal | 69.48／121.05 ms | 88.95／145.30 ms |

[两组测速读回](artifact/b1-readback.json)

## 正式结论

| 数据集 | 方法 | clean | 六景等权均值 | Low urban |
| --- | --- | ---: | ---: | ---: |
| LoRa | 冻结实增益对照 | 95.5467% | 82.2967% | 62.1167% |
| LoRa | 末端融合 | 91.9033% | 32.0189% | 24.8100% |
| LoRa | 阶段间反馈 | 93.2167% | 31.7378% | 24.2667% |
| WiSig | 冻结 DURA 对照 | 86.6155% | 79.3768% | 68.8089% |
| WiSig | 末端融合 | 86.4738% | 43.3806% | 31.1917% |
| WiSig | 阶段间反馈 | 86.5381% | 44.5492% | 31.4786% |

阶段间反馈相对末端融合，LoRa 六景均值降低 0.2811 个百分点，95% 配对区间为 −0.4317 至 −0.1211 个百分点。WiSig 提高 1.1687 个百分点，区间为 +1.0932 至 +1.2414 个百分点。两版在两侧受扰测试中明显低于直通和匹配强对照，均未达到双数据集验收。排除已知研发样本的敏感性分析与全部登记样本方向一致。

[完整报告](artifact/analysis/report.md) · [逐景准确率](artifact/analysis/overall.csv) · [同包配对](artifact/analysis/paired.csv) · [分组诊断](artifact/analysis/groups.csv)
