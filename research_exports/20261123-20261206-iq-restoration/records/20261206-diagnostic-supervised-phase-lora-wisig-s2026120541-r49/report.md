# 相位监督后的源 U 留出诊断

实验 `20261206-diagnostic-supervised-phase-lora-wisig-s2026120541-r49`；代码 `e2e651b065481c51d8397f71f225ec9b8ee3c257`。两侧各使用 60 个训练外本侧源 U 包，低郊区及低城区模拟观测；冻结本侧 r48 两版与 r46 global_raw，未读取 TX 真值或目标数据。

预测为实际 global phase 头输出绝对值，误差为该输出与源配对相位因子间最短圆弧；单位 rad。其他接收作用分量也可承担相位，因此该误差描述单一头部而非整个算子。

| 数据集／场景 | 版本 | 源参考相位绝对值中位数 | 预测绝对值中位数 | 最短圆弧误差中位数 |
|---|---|---:|---:|---:|
| lora／practical_low_suburban | phase05 | 1.448 | 0.016 | 1.463 |
| lora／practical_low_suburban | phase20 | 1.448 | 0.043 | 1.487 |
| lora／practical_low_suburban | parent | 1.448 | 0.004 | 1.444 |
| lora／practical_low_urban | phase05 | 1.354 | 0.015 | 1.358 |
| lora／practical_low_urban | phase20 | 1.354 | 0.042 | 1.367 |
| lora／practical_low_urban | parent | 1.354 | 0.007 | 1.350 |
| wisig／practical_low_suburban | phase05 | 0.055 | 0.000 | 0.055 |
| wisig／practical_low_suburban | phase20 | 0.055 | 0.002 | 0.055 |
| wisig／practical_low_suburban | parent | 0.055 | 0.004 | 0.054 |
| wisig／practical_low_urban | phase05 | 0.267 | 0.001 | 0.266 |
| wisig／practical_low_urban | phase20 | 0.267 | 0.001 | 0.268 |
| wisig／practical_low_urban | parent | 0.267 | 0.004 | 0.262 |

源配对监督下，LoRa phase20 的头部输出绝对值中位数为 0.043／0.042 rad，父版为 0.004／0.007 rad，源参考为 1.448／1.354 rad；误差中位数未改善。WiSig 的输出中位数仍接近零。源 V 结果未建立净纠错收益；需用直接注入仿真已知相位的反事实区分可估性和当前求解对相位的利用。

N607 LoRa GPU7、WiSig GPU0；两侧输出核验各 60 源包、训练及真值／目标读取为零。完整分位数见 oracle.json。
