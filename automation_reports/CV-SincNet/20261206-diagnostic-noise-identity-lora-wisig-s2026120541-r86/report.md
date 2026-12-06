# 留出源包已知噪声与身份保持反事实

复用各侧 60 个与 r60 训练物理包不重叠的源 U 包和低郊区／低城区模拟，分别冻结同侧 r75 hard05 与 r83 两个版本。对同包同噪声观察比较学习噪声和将已知模拟噪声同时注入两阶段求解的反事实；记录输出对相位对齐且对应时移参考的 NMSE，以及本侧冻结默认识别器输出与同包 Clean 判决的一致数及配对变化。Clean 判决一致是无标签代理，非真实 TX 准确率。已知噪声只用于诊断。

无训练、TX 真值、源 V 或目标数据读取；各侧数据和权重独立。LoRa 原生 8192 点，WiSig 256 点；相同路径先做真实权重无查询 smoke。代码 957f4f0490fd238625c4075d37dae0fb3bb735f6；两阶段噪声注入、原生长度与同坐标定向检查通过，独立 P0/P1 审查无阻塞。N607 GPU5/2 可用显存 5674/4268 MiB；r85 使用 GPU1/6/0/3，保持运行；来源、命令、路径和停止规则见 experiment.json。

## 留出源 U 反事实结果

每侧每场景 60 个未参与训练池的物理包；下表为冻结识别器对恢复波形的判决与同包 Clean 判决一致数。已知模拟噪声仅作诊断，注入同一冻结模型的两个阶段；改一致／改不一致为同包配对。它们是无标签代理，不能当作真实 TX 准确率。

| 数据集／场景／模型 | 学习噪声一致数 | 已知噪声一致数 | 改一致／改不一致 | 输出 NMSE 中位数：学习／已知噪声 |
|---|---:|---:|---:|---|
| lora / practical_low_suburban / r75_hard05 | 21 | 32 | 12／1 | 1.1340／1.1579 |
| lora / practical_low_suburban / overlap025 | 22 | 32 | 11／1 | 1.1541／1.1560 |
| lora / practical_low_suburban / overlap100 | 22 | 31 | 11／2 | 1.1662／1.1632 |
| lora / practical_low_urban / r75_hard05 | 16 | 25 | 11／2 | 1.1919／1.1959 |
| lora / practical_low_urban / overlap025 | 14 | 21 | 10／3 | 1.1940／1.1955 |
| lora / practical_low_urban / overlap100 | 17 | 22 | 10／5 | 1.2248／1.1959 |
| wisig / practical_low_suburban / r75_hard05 | 51 | 56 | 5／0 | 0.0102／0.0057 |
| wisig / practical_low_suburban / overlap025 | 51 | 56 | 5／0 | 0.0103／0.0058 |
| wisig / practical_low_suburban / overlap100 | 51 | 56 | 5／0 | 0.0103／0.0058 |
| wisig / practical_low_urban / r75_hard05 | 36 | 36 | 3／3 | 0.3829／0.2356 |
| wisig / practical_low_urban / overlap025 | 36 | 37 | 4／3 | 0.3832／0.2352 |
| wisig / practical_low_urban / overlap100 | 37 | 37 | 3／3 | 0.3935／0.2404 |

已知噪声下 LoRa 两场景与 WiSig 低郊区的一致数增加；WiSig 低城区对三种冻结模型分别变化 0、+1、0 包，但输出 NMSE 中位数下降。60 包样本较小，代理一致与波形 NMSE 变化不必同步。结果提示继续检查 WiSig 低城区的接收作用与输出状态；不能由此归因于单一模块。源 U 诊断 COMPLETE，source_truth_reads=target_reads=0，未进行训练。
