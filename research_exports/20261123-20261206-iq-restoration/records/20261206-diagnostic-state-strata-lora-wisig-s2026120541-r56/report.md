# 接收作用与恢复轨迹按模拟时移分组

实验 `20261206-diagnostic-state-strata-lora-wisig-s2026120541-r56`；代码 `d8a6b0b29fe70295e943eca595a90481b938d610`。每侧各 60 个训练外本侧源 U 包、低郊区和低城区各固定模拟一次，其中无时移和模拟因果时移各 30 包。冻结 r51 两版本及 r37 父模型；未读 TX 真值或目标数据。

下表为 32／128 窗口版本，列出预测 A(aligned) 相对无噪声 signal、coarse 相对 aligned、第二阶段 state 相对 aligned、最终输出相对时移参考的逐包 RMS 比中位数。其他模型、已知噪声及按 Clean 判决一致性分组见 stft.json。

| 数据集／场景 | 时移组 | 样本数 | 接收作用／coarse／state2／输出相对误差中位数 |
|---|---|---:|---|
| lora／practical_low_suburban | no_delay | 30 | 1.143／1.141／1.132／1.130 |
| lora／practical_low_suburban | causal_delay | 30 | 1.367／1.369／1.356／0.928 |
| lora／practical_low_urban | no_delay | 30 | 1.367／1.249／1.119／1.117 |
| lora／practical_low_urban | causal_delay | 30 | 1.427／1.401／1.328／1.108 |
| wisig／practical_low_suburban | no_delay | 30 | 0.141／0.105／0.118／0.099 |
| wisig／practical_low_suburban | causal_delay | 30 | 1.429／1.397／1.397／0.108 |
| wisig／practical_low_urban | no_delay | 30 | 0.582／0.725／0.669／0.668 |
| wisig／practical_low_urban | causal_delay | 30 | 1.504／1.408／1.386／0.609 |

WiSig 低郊区的接收作用误差中位数由无时移组 0.141 升至模拟因果时移组 1.429；低城区由 0.582 升至 1.504。LoRa 两组均较高。时移组各仅 30 包；这些波形误差受相位、边界和时移共同影响，不能单独归因。后续可对当前冻结模型做已知时移反事实。

N607 LoRa GPU7、WiSig GPU0；各侧输出核验 60 源包和零训练／真值／目标读取。
