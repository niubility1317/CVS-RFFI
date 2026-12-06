# 同坐标接收算子源 U 反事实

实验 `20261206-diagnostic-consistent-action-lora-wisig-s2026120541-r43`；代码 `b60421c23a3a945fb0233f858cf13d4c28b7e87f`。两侧分别使用 60 个训练外本侧源 U 包，低郊区与低城区固定模拟观测，冻结本侧 r42 两版及 r37 父版；无 TX 真值和目标读取。指标为恢复后与同包 Clean 冻结识别器判决一致的包数，每格 60 包。

求解器专用已知算子保留模型的阶段残差估计算子；同坐标已知算子在每阶段残差投影和求解器中使用同一模拟 A/A*，模型估计的时移、coarse、prior 和最终输出坐标保留。已知噪声仅来自本次仿真。

| 数据集／场景 | 版本 | 原始受扰 | 学习恢复 | 仅求解器已知算子 | 同坐标已知算子 | 已知噪声 | 同坐标已知算子及噪声 |
|---|---|---:|---:|---:|---:|---:|---:|
| lora／practical_low_suburban | spectral1 | 25 | 21 | 17 | 13 | 30 | 26 |
| lora／practical_low_suburban | spectral4 | 25 | 21 | 15 | 14 | 30 | 26 |
| lora／practical_low_suburban | parent | 25 | 20 | 18 | 17 | 32 | 26 |
| lora／practical_low_urban | spectral1 | 16 | 19 | 15 | 15 | 24 | 21 |
| lora／practical_low_urban | spectral4 | 16 | 18 | 15 | 15 | 24 | 16 |
| lora／practical_low_urban | parent | 16 | 17 | 16 | 15 | 28 | 22 |
| wisig／practical_low_suburban | spectral1 | 50 | 50 | 47 | 47 | 56 | 49 |
| wisig／practical_low_suburban | spectral4 | 50 | 50 | 47 | 48 | 56 | 49 |
| wisig／practical_low_suburban | parent | 50 | 50 | 46 | 47 | 56 | 49 |
| wisig／practical_low_urban | spectral1 | 38 | 38 | 28 | 30 | 37 | 33 |
| wisig／practical_low_urban | spectral4 | 38 | 38 | 28 | 31 | 37 | 33 |
| wisig／practical_low_urban | parent | 38 | 37 | 28 | 28 | 38 | 32 |

在每个数据集和场景中，同坐标真实算子单独替换仍使一致数相对学习恢复减少。例如 spectral1 在 LoRa 低郊区 21→13，在 WiSig 低城区 38→30。此诊断表明，在保留当前学习到的时移、coarse、prior 和输出方式时，仅修正模拟算子不足以改善代理判决；它不证明某个单一模块是原因。已知噪声与已知算子合用也未稳定优于只用已知噪声。需进一步检查求解状态与输出坐标、信号保持的关系。

N607 LoRa GPU7、WiSig GPU0；两侧输出核验各 60 源包，训练和真值／目标读取为零。配对变化见 oracle.json，所有读出均为无标签判决一致性代理。
