# 同一原生骨架的粗恢复与后段强度筛查

- run_id：`20261201-phase1-unified-stage-refinement-source-s2026120301-r02`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

两侧在登记源 V 的同包七景，用同一强度规则比较源选强分支的内部粗恢复和后段修正。用 CUDA Graph 计算两分支一次，两侧冻结后独立连接源 V 真值。 r02 只调整跨 NumPy 边界的判决转换，沿用 r01 科学矩阵。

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

## 双侧源 V 七景结果

N607 执行和独立评分 **VERIFIED**。LoRa 从登记的 12,000 个源 V 物理包中按 5 个接收机各固定抽取 240 个，与先前 300 包面板不重合。WiSig 复用原有的全部 1,800 个源 V 物理包。两侧七景逐包预测均冻结后，CPU 评分器按物理 ID 连接各自源 V 真值。训练步数和目标访问均为 0。

同一个双分支恢复器输出源选强分支的粗恢复与完整恢复。LoRa 的后段是实增益细化，WiSig 的后段是 R17 展开后验求解。用 `粗恢复 + α × (完整恢复 − 粗恢复)` 生成三个共用强度。原生 IQ 仍为 LoRa `complex64 [B,8192]` 和 WiSig `float32 [B,2,256]`、I 在前。按同样的强度规则读取两侧，冻结识别器在各自恢复器外。CUDA Graph 复用每包两条分支的前向和各档已有结果。各侧预测墙钟时间含真实权重加载和烟测，LoRa 460.57 秒，WiSig 28.01 秒。LoRa 同时包含六景源信道模拟。

完整强分支一行给出准确率，其他行给出相对同一完整强分支的百分点差值。

| 数据集 | 读出 | Clean | 六景等权均值 | 低城区 | 六景 95% 配对区间 |
| --- | --- | ---: | ---: | ---: | --- |
| LoRa | 完整强分支 | 98.6667% | 83.4861% | 63.5833% | 对照 |
| LoRa | 仅粗恢复 | +0.1667 pp | −2.2083 pp | −5.9167 pp | −2.8198 至 −1.5278 pp |
| LoRa | 后段 0.5 倍 | +0.0833 pp | −0.8333 pp | −2.2500 pp | −1.3194 至 −0.3330 pp |
| LoRa | 后段 1.5 倍 | 0.0000 pp | −0.9444 pp | −4.0833 pp | −1.5972 至 −0.2917 pp |
| LoRa | 完整＋直通保护 | −0.1667 pp | 0.0000 pp | 0.0000 pp | 0.0000 至 0.0000 pp |
| WiSig | 完整强分支 | 98.5000% | 94.6389% | 87.4444% | 对照 |
| WiSig | 仅粗恢复 | +0.1667 pp | −2.4074 pp | −7.6111 pp | −2.8333 至 −1.9722 pp |
| WiSig | 后段 0.5 倍 | +0.1111 pp | −0.5278 pp | −2.5556 pp | −0.7685 至 −0.2685 pp |
| WiSig | 后段 1.5 倍 | −0.1111 pp | −0.1389 pp | −0.1667 pp | −0.4074 至 +0.1389 pp |
| WiSig | 完整＋直通保护 | +0.1111 pp | 0.0000 pp | 0.0000 pp | 0.0000 至 0.0000 pp |

- 从粗恢复接回完整后段，LoRa 六景改对 363 条、改错 204 条、净增 159 条，低城区净增 71 条。WiSig 六景改对 365 条、改错 105 条、净增 260 条，低城区净增 137 条。
- 0.90 直通保护在 LoRa Clean 净减 2 条，在 WiSig Clean 净增 2 条，两侧六个受扰场景正误均保持。LoRa 接收机 `pluto_1` 的 Clean 降幅为 1.2500 个百分点。旧融合在 LoRa 的七景正误与带保护强分支逐包一致，在 WiSig 的六景则少判对 172 条。
- 三档强度均未取得共同晋级资格。保留完整后段有源域同包依据。本轮没有新一轮正式目标预测或正式成绩。

`r01` 两侧在烟测比较判决时遇到隔离环境的 NumPy 类型冲突。修复改为从 PyTorch 提取整数，再由当前 NumPy 生成数组。独立 `r02` 保持采样、权重、读出和晋级标准，真实权重烟测及七景评分通过。[发布读回](project:/local_artifacts/20261201-phase1-unified-stage-refinement-source-s2026120301-r02/launch-verification.json) · [逐包归因摘要](artifact/analysis-evidence.json) · [LoRa 完整评分](artifact/lora-source-scores.json) · [WiSig 完整评分](artifact/wisig-source-scores.json) · [r01 失败证据](project:/local_artifacts/20261201-phase1-unified-stage-refinement-source-s2026120301-r01/failure.json)
