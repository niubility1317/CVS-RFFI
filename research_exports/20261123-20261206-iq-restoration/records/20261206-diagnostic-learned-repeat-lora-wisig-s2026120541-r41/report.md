# 已学习重复方向及同权重关停

实验 `20261206-diagnostic-learned-repeat-lora-wisig-s2026120541-r41`，代码 `ebf63e5f38fbc78e509b04e56bd4bb42c0be5544`。两侧分别使用 60 个训练外本侧源 U 包，在低郊区与低城区使用固定模拟受扰观测。冻结本侧 r40 两版及 r37 父版；无 TX 真值和目标读取。冻结识别器对 Clean 的判决作为无标签一致性代理。

门系数为首阶段绝对逐位置实系数的包内均值，再取包间中位数。重复分量为频域 gain 前的该系数乘重复方向，其 RMS 除以已知模拟噪声 RMS；关停在同一已训练权重下移除该项并重新运行两阶段。

| 数据集／场景 | 版本 | 门系数中位数 | 重复分量／真实噪声 RMS 中位数 | 学习读出一致数 | 关停一致数 | 关停相对学习改一致／改不一致 |
|---|---|---:|---:|---:|---:|---:|
| lora／practical_low_suburban | repeat35 | 0.301 | 0.407 | 19 | 23 | 5／1 |
| lora／practical_low_suburban | repeat100 | 0.676 | 0.910 | 23 | 23 | 1／1 |
| lora／practical_low_urban | repeat35 | 0.299 | 0.266 | 19 | 17 | 0／2 |
| lora／practical_low_urban | repeat100 | 0.831 | 0.772 | 14 | 17 | 3／0 |
| wisig／practical_low_suburban | repeat35 | 0.017 | 0.062 | 50 | 51 | 1／0 |
| wisig／practical_low_suburban | repeat100 | 0.019 | 0.069 | 50 | 50 | 0／0 |
| wisig／practical_low_urban | repeat35 | 0.026 | 0.016 | 38 | 38 | 0／0 |
| wisig／practical_low_urban | repeat100 | 0.033 | 0.022 | 38 | 38 | 0／0 |

repeat100 在 LoRa 低城区的重复分量／噪声 RMS 中位数为 0.772，关停后一致数从 14 增至 17；WiSig 低城区该比值为 0.022，关停前后一致数均为 38。源 U 的这 60 包读出只说明模块参与与无标签代理，准确率及区间以 r40 源 V 评分为准。LoRa 中心频带噪声误差改善伴随外侧频带误差增大；WiSig 中间频带误差仍接近 1。

N607 LoRa GPU7 与 WiSig GPU0 的诊断输出已核验，源包各 60，训练、真值与目标读取均为零。
