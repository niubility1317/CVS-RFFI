# 两数据集融合训练与实际测试提速

- run_id：`20261130-phase1-first-increment-throughput-s2026115567-r01`
- group_id：`phase1-fusion-throughput-exact-replay`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：已完成测速与归档回放校验。

## 目的与对照

同权重比较源训练梯度计算和既有筛查逐包预测。LoRa 批处理 clean 参考与冻结头，WiSig 并行生成源视图并复用冻结 R02/R07。两组预测逐项重放既有归档。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

实际耗时、范围和逐项一致性见本页实测结果。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 实测结果

同卡交替计时。已有 LoRa RTL-SDR 8 的 800 包和 WiSig 14-7 的 1,200 包各回放 clean、低城区。12,800 个候选、锚点和首阶段分类与归档逐项一致。未读取 TX 真值，未更新权重。

| 数据集 | 训练前向、反向和裁剪中位数 | 降幅 | 两景端到端 | 降幅 | 一致分类 |
|---|---:|---:|---:|---:|---:|
| LoRa | 239.84 → 219.81 ms | 8.3% | 31.61 → 30.13 s | 4.7% | 3,200 |
| WiSig | 154.18 → 71.01 ms | 53.9% | 4.80 → 2.70 s | 43.7% | 9,600 |

LoRa 预计算 12,000 个授权源 clean 参考与冻结 E104 表征用时 11.98 秒。WiSig 复用冻结 R02/R07 及原首 MAP 的准备耗时 14.32 秒。WiSig 12,000 个原定源信道观测生成由 81.65 → 18.39 秒，输出逐字节一致。训练梯度的相对 L2 差为 LoRa 1.61e-07、WiSig 1.09e-06，两侧损失一致。

两景端到端计入读数、信道生成和推理。训练记录为实测单步开销及准备时间。七景正式测试和整次重新训练耗时尚未由这项诊断测量。

[LoRa 测速](project:/local_artifacts/20261130-phase1-first-increment-throughput-s2026115567-r01/readback/lora.json) · [WiSig 测速](project:/local_artifacts/20261130-phase1-first-increment-throughput-s2026115567-r01/readback/wisig.json)
