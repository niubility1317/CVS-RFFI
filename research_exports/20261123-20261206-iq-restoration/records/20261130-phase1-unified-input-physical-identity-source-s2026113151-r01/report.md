# 共用恢复器物理分支识别保持对照

- run_id：`20261130-phase1-unified-input-physical-identity-source-s2026113151-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED。两侧训练与固定源域配对筛查完成。两侧均未达到晋级要求。

## 目的与对照

Matched original fit data and budget; add supervised bounded physical output in both datasets.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧各冻结第 400 步权重和同一 1,692,985 参数骨架。LoRa 准备与训练为 32.01 和 165.08 秒，WiSig 为 5.95 和 135.53 秒。对照为匹配训练包的上轮原冻结权重，仅用于新源 U 面板的推理。本候选使用受扰物理输出 KL 权重 0.5、clean 物理输出 KL 权重 0.25。两侧训练、筛查的源 U 真 TX、源 V 和目标读取数均为零。

以下为每侧 128 个全新源 U 包中，与同包 clean 冻结默认头一致的判决数。两代的物理分支均按输入 RMS 的 0.35 限幅，使用同一视图估计。

| 数据集、视图 | 直通 | 上轮限幅物理 | 本轮限幅物理 | 上轮融合 | 本轮融合 | 本轮融合较直通 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRa clean | 128 | 26 | 98 | 127 | 127 | −1 |
| LoRa High | 116 | 21 | 93 | 117 | 115 | −1 |
| LoRa Low urban | 59 | 20 | 38 | 59 | 59 | 0 |
| WiSig clean | 128 | 116 | 126 | 128 | 128 | 0 |
| WiSig High | 122 | 104 | 121 | 122 | 123 | +1 |
| WiSig Low urban | 73 | 62 | 66 | 70 | 74 | +1 |

限幅物理分支的一致性在两侧六个比较单元均有改善，六个单元仍低于直通。移动到融合输出后，LoRa 只有 High 发生变化，相对上轮损失 2 包。WiSig Low urban 相对上轮净增 4 包，相对直通净增 1 包。当前两侧 Low urban 均未达到净增 3 包，LoRa High 也低于阈值。

LoRa clean 的限幅物理输出中位 NMSE 约 0.1225，接近 0.35 限幅半径的平方。融合读出保持了大部分 clean 判决，这个现象仍暴露出物理分支在 clean 输入上经常达到限幅。另保留各分支逐包净改变、置信度子集和波形误差。

[两侧独立读回](artifact/readback.json)
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
