# 留出源 U 同状态输出坐标诊断

复用每侧 60 个训练池外源 U 包、同侧 r75 hard05 与 r83 两版及低郊区／低城区模拟。对每个冻结模型仅运行一次原学习前向，从同一最终状态读取原 T(x)、canonical x、估计 A(x)、模拟已知 A(x)。模拟已知作用只用于源诊断，不重新求解或用于部署，四读出不构成推理选路。

比较本侧冻结默认 F 与同包 Clean 判决的一致数及相对 T(x) 的配对变化与接收机分层 95% 区间。一致数是无标签代理，不是 TX 准确率。四种输出的 NMSE 分别比较带时移的相位对齐参考、canonical 相位对齐参考和两种观测坐标对应的模拟无噪信号；不同坐标的 NMSE 不应直接当作同一目标相减。无源 V、TX 真值、目标或训练。

LoRa 原生 8192 点、WiSig 256 点，先做真实权重／默认头无查询 smoke。代码 912f29586a78ebbd1f0baeee0326817b7416b2d1；两长度同状态与无修改测试、独立 P0/P1 审查通过。N607 GPU5/2 余量 5916/4496 MiB，父版已源评分且 target_reads=0，新根未占用；r85 四卡保持。命令、路径和停止规则见 experiment.json。

## 留出源 U 同状态结果

每侧每景 60 个训练池外源 U 包。T(x)、canonical x、A_est(x)、A_true(x) 来自同一已训练前向的最终状态；下表为各输出与同包 Clean 冻结 F 判决一致的包数和 canonical 相对 T 的配对区间。此为无标签代理，不是 TX 识别准确率。

| 数据集／场景／模型 | T(x) | canonical x | A_est(x) | A_true(x) | canonical−T 净百分点及 95% 区间 |
|---|---:|---:|---:|---:|---|
| lora / practical_low_suburban / r75_hard05 | 21 | 44 | 21 | 20 | +38.33 [+26.67, +51.67] |
| lora / practical_low_suburban / overlap025 | 22 | 47 | 23 | 22 | +41.67 [+30.00, +55.00] |
| lora / practical_low_suburban / overlap100 | 22 | 45 | 23 | 19 | +38.33 [+26.67, +50.00] |
| lora / practical_low_urban / r75_hard05 | 16 | 30 | 18 | 18 | +23.33 [+13.33, +33.33] |
| lora / practical_low_urban / overlap025 | 14 | 27 | 14 | 15 | +21.67 [+10.00, +33.33] |
| lora / practical_low_urban / overlap100 | 17 | 29 | 14 | 18 | +20.00 [+8.33, +30.00] |
| wisig / practical_low_suburban / r75_hard05 | 51 | 51 | 52 | 49 | +0.00 [-5.00, +5.00] |
| wisig / practical_low_suburban / overlap025 | 51 | 51 | 50 | 49 | +0.00 [-5.00, +5.00] |
| wisig / practical_low_suburban / overlap100 | 51 | 52 | 50 | 49 | +1.67 [+0.00, +5.00] |
| wisig / practical_low_urban / r75_hard05 | 36 | 35 | 37 | 34 | -1.67 [-5.00, +0.00] |
| wisig / practical_low_urban / overlap025 | 36 | 37 | 36 | 36 | +1.67 [+0.00, +5.00] |
| wisig / practical_low_urban / overlap100 | 37 | 37 | 38 | 37 | +0.00 [+0.00, +0.00] |

在模拟面板上，canonical x 的 LoRa 一致数较 T(x) 明显增加，WiSig 变化较小。该面板按固定规则包含约半数已知模拟因果时移，且不同数据集响应不同；这只提示在真实源 V 同包对照中检验统一输出状态，不能据此声称识别提升或制定数据集专属输出。配对区间按源接收机分层重采样，样本量每景 60。各自坐标 NMSE 参照不同，不能直接跨列相减；详见 output-coordinate.json。

诊断仅使用训练池外同侧源 U，冻结识别器作为 Clean 判决代理；source_truth_reads=target_reads=0。
