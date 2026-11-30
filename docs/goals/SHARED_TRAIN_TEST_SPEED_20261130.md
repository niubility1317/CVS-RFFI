# LoRa 与 WiSig 融合恢复的训练和测试加速

在 N607 的同一张 RTX 3090 上复用已从头训练并冻结的 Innovation 权重、数据集对应的冻结识别器和原默认头。合批训练和大批推理均以原 FP32 计算路径为对照。验证使用相同的物理包和模型，测速时交替运行原路径与加速路径。 [候选权重和正式成绩](SHARED_TWO_FRESH_RETRAINS_20261130.md)

## 训练

| 数据集 | 合批前单步中位耗时 | 合批后 | 耗时下降 | 核对结果 |
|---|---:|---:|---:|---|
| LoRa，源 U batch 2 | 941.17 ms | 540.90 ms | 42.53% | 12/12 次更快，计数一致，梯度最大绝对差 3.58e-7，通过 |
| WiSig，源 U batch 16 | 850.41 ms | 519.54 ms | 38.91% | 12/12 次更快，梯度最大绝对差 1.83e-3，超出容差 |

训练合批将同一批物理包的受扰和 clean 前向合并，优化目标、样本数和优化器预算沿用既定设置。测量包含恢复、教师前向、损失、反向和梯度裁剪。共 2 次预热和 12 次配对测量。LoRa 合批通过预登记数值检查，已接入正式训练的 `distillation_batched_datasets` 配置，只为后续新登记运行显式启用。WiSig 沿用分别前向。 [LoRa 原始测量](E:/type10-7/local_artifacts/20261130-phase1-shared-batch-speed-s2026113019-r01/lora.json) · [WiSig 原始测量](E:/type10-7/local_artifacts/20261130-phase1-shared-batch-speed-s2026113019-r01/wisig.json)

另一个改动减少 LoRa 教师输入的 CPU 传输开销和两侧每步计数的主机同步。两侧损失与伪标签计数逐值一致，梯度通过预登记容差。16 次配对中两侧各有 9 次更快，单步中位耗时分别下降 0.90% 和 1.78%。 [LoRa 原始测量](E:/type10-7/local_artifacts/20261130-phase1-shared-io-speed-s2026113019-r01/lora.json) · [WiSig 原始测量](E:/type10-7/local_artifacts/20261130-phase1-shared-io-speed-s2026113019-r01/wisig.json)

## 固定测试包复核

LoRa 使用 `b200_2` 的物理位置 1200–1327，每景 128 包。WiSig 使用 Main `cross_rx` 盲顺序的前 1,024 个物理包，每景 1,024 包。批量由独立源域测速预先固定为 LoRa 16、WiSig 128。四个单元中新旧现场预测均与原正式归档的 Innovation 候选行完全一致。两套历史测试均已曝光。本次核对预测逐包等值，未连接真值。

| 数据集和场景 | 原批量 → 加速批量 | 原推理中位耗时 | 加速后 | 耗时下降 | 预测差异 |
|---|---:|---:|---:|---:|---:|
| LoRa clean | 4 → 16 | 4.489 s | 1.329 s | 70.41% | 0/128 |
| LoRa 低城区 | 4 → 16 | 4.576 s | 1.391 s | 69.60% | 0/128 |
| WiSig clean | 32 → 128 | 3.730 s | 1.199 s | 67.85% | 0/1,024 |
| WiSig 低城区 | 32 → 128 | 3.713 s | 1.425 s | 61.61% | 0/1,024 |

每景 2 次预热和 3 次配对，四个单元均为 3/3 次更快。LoRa 低城区同批观测生成另耗时 5.420 秒，按观测生成与推理两部分合计由约 10.00 秒降至 6.81 秒，下降 31.86%。独立计时的 CPU/GPU 预取试验反而增加 4.61% 的中位耗时，正式入口继续逐景生成。下一新运行可在登记的运行配置中设 `distillation_batched_datasets` 为 `["lora"]`、`prediction_batches` 为 `{"lora": 16, "wisig": 128}`。源测速与固定测试包结果适用于这对已验证的 Innovation 权重与默认头，其他候选和完整七景仍须各自固定并验证。 [LoRa 目标包计时](E:/type10-7/local_artifacts/20261130-phase1-shared-fixed-batch-check-s2026113019-r01/lora.json) · [WiSig 目标包计时](E:/type10-7/local_artifacts/20261130-phase1-shared-fixed-batch-check-s2026113019-r01/wisig.json)

完整矩阵可继续复用已固定匹配对照，并沿用已验证的 LoRa 接收机分片。Extended 的正式预测采用分片后提前 81 分 19 秒，105 个 LoRa 预测单元与原串行版逐字节一致。模型识别性能仍由新候选按预登记预测和独立评分确定。 [接收机分片的正式结果](SHARED_TWO_FRESH_RETRAINS_20261130.md#复用-gpu-2-加速-extended-正式预测)
