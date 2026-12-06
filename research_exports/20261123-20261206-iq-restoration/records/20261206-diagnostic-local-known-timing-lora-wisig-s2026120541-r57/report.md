# 冻结恢复器的源仿真已知时移反事实

实验 `20261206-diagnostic-local-known-timing-lora-wisig-s2026120541-r57`，代码 `2976971282c0c8fc7daa19810d3004339336658d`。各侧 60 个训练外源 U 包，每个场景无时移／模拟因果时移各 30 包，冻结本侧 r51 两版本和 r37 父版；未读取 TX 真值或目标数据。

反事实将模型原 timing gate 临时替换为同包仿真 0／24 点时移，沿原 timing 的 advance、接收作用正向／伴随和最终输出路径运行；其他权重固定，后续状态自然重算。判决一致数以同包 Clean 的冻结判决为无标签参照。

| 数据集／场景 | 版本 | 时移组原 gate 中位数 | 时移组动作误差：学习／已知 | 全部 60 包判决一致：学习／已知 | 已知相对学习改一致／改不一致 |
|---|---|---:|---|---|---|
| lora／practical_low_suburban | stft16_64 | 0.1160 | 1.364／0.932 | 21／20 | 0／1 |
| lora／practical_low_suburban | stft32_128 | 0.1259 | 1.367／0.932 | 21／20 | 0／1 |
| lora／practical_low_suburban | parent | 0.1186 | 1.367／0.933 | 20／21 | 1／0 |
| lora／practical_low_urban | stft16_64 | 0.0737 | 1.430／1.286 | 16／16 | 0／0 |
| lora／practical_low_urban | stft32_128 | 0.0791 | 1.427／1.285 | 16／16 | 0／0 |
| lora／practical_low_urban | parent | 0.0745 | 1.435／1.288 | 17／17 | 1／1 |
| wisig／practical_low_suburban | stft16_64 | 0.0065 | 1.429／0.089 | 50／51 | 1／0 |
| wisig／practical_low_suburban | stft32_128 | 0.0072 | 1.429／0.089 | 50／51 | 1／0 |
| wisig／practical_low_suburban | parent | 0.0073 | 1.428／0.089 | 50／51 | 1／0 |
| wisig／practical_low_urban | stft16_64 | 0.0037 | 1.502／0.489 | 37／39 | 3／1 |
| wisig／practical_low_urban | stft32_128 | 0.0037 | 1.504／0.490 | 37／39 | 3／1 |
| wisig／practical_low_urban | parent | 0.0037 | 1.502／0.491 | 37／39 | 3／1 |

WiSig 32／128 版本低城区的模拟时移组接收作用相对误差中位数 1.504→0.490；全部 60 包的一致数 37→39，改一致 3、改不一致 1。LoRa 两版低城区一致数均为 16→16。已知时移明显影响动作误差，但小样本代理的判决变化有限；真实时移不提供给训练或推理。

N607 LoRa GPU7、WiSig GPU0；各侧输出核验 60 源包，训练及真值／目标读取均为零。
