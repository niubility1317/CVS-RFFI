# 噪声剂量的匹配源 U 反事实

实验 `20261206-diagnostic-noise-scale-lora-wisig-s2026120541-r35`；代码 `446b87c2389d2b5b4af878c0943682c99bdca828`。各侧独立使用本侧 60 个未参与训练的源 U 包，在低郊区和低城区使用同一模拟扰动；无 TX 真值或目标读取。冻结识别器对 Clean 的判决是无标签一致性代理。

每条读出把首阶段预测噪声在两阶段求解中固定复用；oracle 读出额外用仿真真实噪声计算每包最小二乘带符号实标量。以下计数为每格 60 包，配对差以未缩放复用为基准。

| 数据集／场景 | 版本 | 噪声 RMS 预测／真实中位数 | 最优标量中位数 | 未缩放一致数 | 缩放后一致数 | 改一致／改不一致 |
|---|---|---:|---:|---:|---:|---:|
| lora／practical_low_suburban | dir05 | 0.764 | 1.14 | 20 | 19 | 0／1 |
| lora／practical_low_suburban | dir20 | 0.892 | 0.99 | 18 | 18 | 0／0 |
| lora／practical_low_suburban | parent | 0.455 | 0.61 | 26 | 24 | 1／3 |
| lora／practical_low_urban | dir05 | 0.597 | 1.44 | 16 | 17 | 1／0 |
| lora／practical_low_urban | dir20 | 0.636 | 1.37 | 16 | 17 | 2／1 |
| lora／practical_low_urban | parent | 0.220 | 2.78 | 18 | 20 | 4／2 |
| wisig／practical_low_suburban | dir05 | 0.496 | 0.95 | 50 | 50 | 0／0 |
| wisig／practical_low_suburban | dir20 | 0.673 | 0.71 | 50 | 50 | 0／0 |
| wisig／practical_low_suburban | parent | 0.185 | 1.78 | 51 | 51 | 0／0 |
| wisig／practical_low_urban | dir05 | 0.426 | 1.19 | 37 | 38 | 1／0 |
| wisig／practical_low_urban | dir20 | 0.513 | 1.00 | 37 | 38 | 1／0 |
| wisig／practical_low_urban | parent | 0.184 | 1.93 | 37 | 39 | 2／0 |

各格最优标量的中位数不一，但匹配剂量反事实的一致数变化很小。LoRa dir05 低郊区完整已知噪声一致 33／60，相同阶段零复用 20／60、最优实标量复用 19／60；低城区对应 27／60、16／60、17／60。由此仅能推断在这批仿真包上，单个整体实数校准不足以重现完整已知噪声读出的差异；该结果指向噪声方向或频率细节，不能排除其他交互。两个数据集的结果和逐包配对计数均见 oracle.json。

N607 LoRa GPU7、WiSig GPU0；两侧结果均核实 60 包和零真值／目标读取。oracle 使用仿真已知噪声，仅用于源域诊断。
