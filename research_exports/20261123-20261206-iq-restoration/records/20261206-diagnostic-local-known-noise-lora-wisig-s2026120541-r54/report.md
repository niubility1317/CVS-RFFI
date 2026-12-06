# 局部时频恢复器的已知噪声反事实

实验 `20261206-diagnostic-local-known-noise-lora-wisig-s2026120541-r54`；代码 `65736e93da373e040bb02ffa88ffba83b10c59be`。各侧分别使用 60 个未参与训练的源 U 包，低郊区与低城区固定模拟观测；冻结同侧 r51 两版本与 r37 父版，无 TX 真值、目标读取或训练。每格为与同包 Clean 的冻结识别器判决一致的包数。

用同包同视图仿真已知噪声替换两阶段估计噪声，保留其他学习参数；后续状态随替换自然变化。已知噪声仅用于源仿真诊断。

| 数据集／场景 | 版本 | 原受扰一致数 | 学习噪声一致数 | 已知噪声一致数 | 已知相对学习改一致／改不一致 |
|---|---|---:|---:|---:|---:|
| lora／practical_low_suburban | stft16_64 | 25 | 21 | 31 | 12／2 |
| lora／practical_low_suburban | stft32_128 | 25 | 21 | 31 | 12／2 |
| lora／practical_low_suburban | parent | 25 | 20 | 32 | 13／1 |
| lora／practical_low_urban | stft16_64 | 16 | 16 | 21 | 7／2 |
| lora／practical_low_urban | stft32_128 | 16 | 16 | 20 | 7／3 |
| lora／practical_low_urban | parent | 16 | 17 | 28 | 12／1 |
| wisig／practical_low_suburban | stft16_64 | 50 | 50 | 56 | 6／0 |
| wisig／practical_low_suburban | stft32_128 | 50 | 50 | 56 | 6／0 |
| wisig／practical_low_suburban | parent | 50 | 50 | 56 | 6／0 |
| wisig／practical_low_urban | stft16_64 | 38 | 37 | 37 | 3／3 |
| wisig／practical_low_urban | stft32_128 | 38 | 37 | 38 | 3／2 |
| wisig／practical_low_urban | parent | 38 | 37 | 38 | 3／2 |

LoRa 低郊区两局部时频模型均由 21／60 增至 31／60；WiSig 低郊区均由 50／60 增至 56／60。WiSig 低城区为 37→37／38，空间较小。LoRa 低城区已知噪声下两版为 21／20，父版为 28；这涉及不同冻结模型的其他组成，提示同时检查其接收作用、先验与输出状态。

N607 LoRa GPU7、WiSig GPU0；各侧输出核验 60 源包，训练及真值／目标读取为零。该小样本无标签代理用于机制定位，正式准确率依据 r51 的独立源 V 评分。
