# 全局相位头与源参考相位

实验 `20261206-diagnostic-global-phase-lora-wisig-s2026120541-r47`；代码 `c15c07e6a63bce6c03d9114f556eedb78801fef1`。两侧各取 60 个训练外本侧源 U 包，两困难场景、冻结同侧 r46 两版本及 r37 父模型；无 TX 真值、目标读取或训练。

通过临时前向钩子读取实际相位头第三项，输出为 π·tanh(logit)。global_raw 对照模拟器构造 aligned 参考时的全局相位因子，global_aligned 对照零；差值以最短圆周角表示。FIR 及空间变化项也可承担相位，故该差值仅作相位规范参照。

| 数据集／场景 | 版本 | 源参考相位绝对值中位数（rad） | 预测全局相位绝对值中位数（rad） | 对参考最短圆弧误差中位数（rad） |
|---|---|---:|---:|---:|
| lora／practical_low_suburban | global_aligned | 1.448 | 0.001 | 0.001 |
| lora／practical_low_suburban | global_raw | 1.448 | 0.004 | 1.444 |
| lora／practical_low_urban | global_aligned | 1.354 | 0.004 | 0.004 |
| lora／practical_low_urban | global_raw | 1.354 | 0.007 | 1.350 |
| wisig／practical_low_suburban | global_aligned | 0.055 | 0.004 | 0.004 |
| wisig／practical_low_suburban | global_raw | 0.055 | 0.004 | 0.054 |
| wisig／practical_low_urban | global_aligned | 0.267 | 0.005 | 0.005 |
| wisig／practical_low_urban | global_raw | 0.267 | 0.004 | 0.262 |

在 global_raw 中，LoRa 两场景预测相位绝对值中位数为 0.004／0.007 rad，而源参考为 1.448／1.354 rad；WiSig 分别为 0.004／0.004 rad，源参考为 0.055／0.267 rad。当前头部接近零，但相位可分配到其他接收作用分量，不能仅凭该项断言整个算子误差。源配对可提供合法相位参考，后续可测试直接的圆周监督。

N607 GPU7、GPU0；两侧结果各核验 60 源包和零目标／真值读取。完整分位数及判决代理见 oracle.json。
