# 末阶段同状态输出坐标反事实

实验 `20261206-diagnostic-action-output-lora-wisig-s2026120541-r44`；代码 `cfab8f4a7dbd156e515832d96307f0ab035a15fb`。两侧分别使用 60 个训练外源 U 包，两个固定模拟困难场景，本侧 r42 两版本和 r37 父模型；无 TX 真值和目标读取。每格为与同包 Clean 冻结识别器判决一致的包数（60 包）。

前三列输出使用同一个学习前向的末阶段 latent 状态：原时移输出 T(x)、估计接收作用输出 A_est(x)、仿真真实接收作用输出 A_true(x)。后三列另使用仿真算子重新求解后的状态，其映回效果只与各自对应的原时移输出配对。

| 数据集／场景 | 版本 | T(x) | A_est(x) | A_true(x) | 真 A 重求解的 T(x) | 真 A 重求解的 A_true(x) | 真 A 与噪声重求解 T／A 输出 |
|---|---|---:|---:|---:|---:|---:|---|
| lora／practical_low_suburban | spectral1 | 21 | 20 | 22 | 13 | 12 | 26／22 |
| lora／practical_low_suburban | spectral4 | 21 | 20 | 24 | 14 | 11 | 26／21 |
| lora／practical_low_suburban | parent | 20 | 21 | 21 | 17 | 14 | 26／25 |
| lora／practical_low_urban | spectral1 | 19 | 18 | 19 | 15 | 15 | 21／16 |
| lora／practical_low_urban | spectral4 | 18 | 17 | 19 | 15 | 13 | 16／17 |
| lora／practical_low_urban | parent | 17 | 19 | 20 | 15 | 16 | 22／19 |
| wisig／practical_low_suburban | spectral1 | 50 | 51 | 43 | 47 | 46 | 49／50 |
| wisig／practical_low_suburban | spectral4 | 50 | 50 | 42 | 48 | 46 | 49／50 |
| wisig／practical_low_suburban | parent | 50 | 51 | 42 | 47 | 45 | 49／50 |
| wisig／practical_low_urban | spectral1 | 38 | 38 | 34 | 30 | 37 | 33／35 |
| wisig／practical_low_urban | spectral4 | 38 | 37 | 34 | 31 | 37 | 33／35 |
| wisig／practical_low_urban | parent | 37 | 37 | 34 | 28 | 37 | 32／35 |

同状态估计 A 映回相对 T 输出，多数单格仅变化 0 至 2 包；WiSig 的同状态真实 A 映回反而降低一致数。WiSig 低城区在真 A 重求解后，真实 A 映回可把 spectral1 的一致数从 30 提至 37，但仍低于对应学习 T 输出的 38；这些比较存在不同状态，不能据此将总差异归因于输出坐标。结果不支持单纯切换输出映射作为双侧修复。

真实算子与噪声只用于源仿真诊断。N607 GPU7 与 GPU0 的两侧结果各核验 60 源包，训练及真值／目标读取为零；逐包比较见 oracle.json。
