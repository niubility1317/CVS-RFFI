# 接收作用保真度训练的源 U 轨迹诊断

实验 `20261206-diagnostic-action-fidelity-lora-wisig-s2026120541-r59`，代码 `9f29650737617d2de1c667a3aa20d869600a019c`。各侧分别使用 60 个训练外源 U 包，在两个困难模拟场景对冻结 r58 两版与 r51 32／128 父版做对照；不读取 TX 真值或目标数据。

下表为无时移／模拟因果时移组（各 30 包）的 A(aligned) 相对无噪声 signal 的 RMS 比中位数；保留模型的实际 timing 与其他估计。

| 数据集／场景 | 版本 | 无时移动作误差中位数 | 因果时移动作误差中位数 | 因果时移 gate 中位数 |
|---|---|---:|---:|---:|
| lora／practical_low_suburban | action09 | 1.105 | 1.328 | 0.1085 |
| lora／practical_low_suburban | action30 | 1.075 | 1.288 | 0.1076 |
| lora／practical_low_suburban | parent | 1.143 | 1.367 | 0.1259 |
| lora／practical_low_urban | action09 | 1.087 | 1.304 | 0.0691 |
| lora／practical_low_urban | action30 | 1.016 | 1.267 | 0.0690 |
| lora／practical_low_urban | parent | 1.367 | 1.427 | 0.0791 |
| wisig／practical_low_suburban | action09 | 0.142 | 1.407 | 0.0063 |
| wisig／practical_low_suburban | action30 | 0.161 | 1.359 | 0.0058 |
| wisig／practical_low_suburban | parent | 0.141 | 1.429 | 0.0072 |
| wisig／practical_low_urban | action09 | 0.537 | 1.449 | 0.0036 |
| wisig／practical_low_urban | action30 | 0.511 | 1.395 | 0.0035 |
| wisig／practical_low_urban | parent | 0.582 | 1.504 | 0.0037 |

例如 LoRa 低城区无时移组，动作误差由父版 1.367 降至 action09 的 1.087、action30 的 1.016；WiSig 同组由 0.582 降至 0.537／0.511。WiSig 因果时移组 gate 中位数仍约 0.004，动作误差仍较高。r58 的同包识别差异区间跨零，动作波形误差下降未建立稳定净纠错。

各分组仅 30 包；预测真值比较使用同包模拟 signal，不构成目标评测。N607 GPU7／GPU0，两侧均核验 60 源包及零训练／真值／目标读取。
