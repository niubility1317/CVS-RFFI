# 扰动方向监督的源 U 反事实诊断

实验 `20261206-diagnostic-direction-oracle-lora-wisig-s2026120541-r34`，代码 `0c44e489387c5a14a87110ac844f108be6f84315`。各侧独立使用 60 个未参与本侧训练的源 U 包，低郊区与低城区各 60 条受扰观测。冻结本侧 r33 dir05、dir20 和 r31 frame256；使用本侧冻结识别器对 Clean 的判决作为无标签一致性代理。真值、目标读取和训练均为零。

| 数据集／场景 | 版本 | 噪声方向余弦中位数 | 学习恢复一致数 | 已知噪声一致数 | 已知噪声相对学习恢复改一致／改不一致 |
|---|---|---:|---:|---:|---:|
| lora／practical_low_suburban | dir05 | 0.870 | 19 | 33 | 15／1 |
| lora／practical_low_suburban | dir20 | 0.883 | 18 | 30 | 13／1 |
| lora／practical_low_suburban | parent | 0.273 | 25 | 31 | 8／2 |
| lora／practical_low_urban | dir05 | 0.857 | 16 | 27 | 13／2 |
| lora／practical_low_urban | dir20 | 0.866 | 16 | 28 | 13／1 |
| lora／practical_low_urban | parent | 0.610 | 18 | 25 | 10／3 |
| wisig／practical_low_suburban | dir05 | 0.467 | 50 | 56 | 6／0 |
| wisig／practical_low_suburban | dir20 | 0.481 | 50 | 56 | 6／0 |
| wisig／practical_low_suburban | parent | 0.318 | 51 | 56 | 5／0 |
| wisig／practical_low_urban | dir05 | 0.496 | 38 | 38 | 2／2 |
| wisig／practical_low_urban | dir20 | 0.499 | 37 | 38 | 4／3 |
| wisig／practical_low_urban | parent | 0.341 | 37 | 38 | 3／2 |

方向监督将 LoRa 低郊区方向余弦中位数从父模型 0.273 提升至 0.870／0.883，低城区从 0.610 提升至 0.857／0.866；两侧总体指标如上。与之对应的 r33 源 V 净纠错区间仍跨零，说明本小样本诊断中的方向拟合改进尚未转化为明确的源 V 判决改善。LoRa 替换已知噪声后仍有额外的一致数增长，需检查预测幅度、方向剩余误差与求解耦合。已知算子仅作用于求解方程，该反事实属于机制诊断。

N607 GPU7 与 GPU0 分别执行 LoRa 和 WiSig；两侧结果文件独立核验 60 包和零真值／目标读取。此处所有一致数是无标签代理，真实准确率以 r33 独立源 V 评分为准。
