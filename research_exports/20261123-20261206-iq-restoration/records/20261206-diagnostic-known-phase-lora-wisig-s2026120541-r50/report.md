# 仿真已知全局相位的同权重反事实

实验 `20261206-diagnostic-known-phase-lora-wisig-s2026120541-r50`；代码 `ce8243b9cfb6c99b14ae5cfdd0d30ead7aee888d`。两侧各使用 60 个训练外本侧源 U 包，在低郊区和低城区冻结本侧 r48 两版本及 r46 global_raw。无 TX 真值、目标读取或训练。指标为同包冻结 Clean 判决一致数。

仅临时用仿真配对参考的全局相位替换模型相位头第三项；FIR、频率斜率、时移和网络权重保持，后续阶段残差、先验及求解会随该项自然变化。

| 数据集／场景 | 版本 | 学习相位一致数 | 已知相位一致数 | 已知相位相对学习改一致／改不一致 |
|---|---|---:|---:|---:|
| lora／practical_low_suburban | phase05 | 19 | 19 | 4／4 |
| lora／practical_low_suburban | phase20 | 21 | 17 | 2／6 |
| lora／practical_low_suburban | parent | 21 | 17 | 2／6 |
| lora／practical_low_urban | phase05 | 16 | 18 | 2／0 |
| lora／practical_low_urban | phase20 | 17 | 17 | 0／0 |
| lora／practical_low_urban | parent | 18 | 17 | 0／1 |
| wisig／practical_low_suburban | phase05 | 50 | 54 | 4／0 |
| wisig／practical_low_suburban | phase20 | 50 | 54 | 4／0 |
| wisig／practical_low_suburban | parent | 50 | 54 | 4／0 |
| wisig／practical_low_urban | phase05 | 38 | 39 | 4／3 |
| wisig／practical_low_urban | phase20 | 38 | 40 | 5／3 |
| wisig／practical_low_urban | parent | 38 | 40 | 5／3 |

WiSig 低郊区三模型均由 50／60 增至 54／60，改一致 4、改不一致 0；低城区增 1 至 2 包。LoRa 则有持平、减少或少量增加；例如 phase20 低郊区由 21 降至 17。单一已知相位注入未显示跨两侧的共同改善。仿真相位只用于诊断，一致数是无标签代理，正式准确率仍依冻结预测后的独立评分。

N607 LoRa GPU7、WiSig GPU0；两侧输出核验各 60 源包，训练及真值／目标读取均为零。
