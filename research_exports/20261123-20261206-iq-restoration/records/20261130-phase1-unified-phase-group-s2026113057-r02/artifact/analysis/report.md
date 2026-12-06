# LoRa 与 WiSig 统一恢复 r02 评估

运行 `20261130-phase1-unified-phase-group-s2026113057-r02`，发布提交 `9dbd07c77307aca80428409f0a0b492e63a6002a`。

## 双数据集性能验收

验收使用全部登记物理包。同一臂须在两侧各自的六景等权均值、低城区和 clean 均达到最强冻结对照，且上述指标对各自的最强对照无超过 1 个百分点的 RX／TX 退化。并列最强的对照均纳入分组检查。

| 臂 | LoRa | WiSig | 同一臂双侧 |
| --- | --- | --- | --- |
| terminal | 未达标 | 未达标 | 未达标 |
| feedback | 未达标 | 未达标 | 未达标 |

历史 Full、Main 和研发面板存在曝光。本次结果按开发性评估解释，排除已知研发样本的结果用于敏感性分析。六景配对计数按包与场景的组合累计，95% 区间来自按接收机分层的配对重采样。评分产物对分组提供点估计和样本数，区间只覆盖总体。

LoRa 无日期元数据，`date_unavailable` 表示日期缺失。分组 CSV 中 TX 保留原标签索引。LoRa 的索引 0 至 9 对应发射机 31 至 40。WiSig 的索引 0 至 5 依次对应 14-10、14-7、20-15、20-19、6-15、8-20。

[完整逐景准确率](overall.csv) · [全部总体配对](paired.csv) · [完整 RX／TX／day 分组](groups.csv)

## 训练与单包成本

两数据集使用同一 `UnifiedPhaseFeedback` 核心，各自训练独立权重。LoRa 保留 8192 点，WiSig 保留 256 点。两臂都按锚点、物理分支、联合训练各 3000 步，LoRa／WiSig 批量分别为 2／16。

| 臂 | 数据集 | 步数 | 训练秒数 | 峰值 CUDA 分配（字节） | 恢复器参数 | 源 U 包数／曝光次数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| terminal | lora | 9000 | 3309.51 | 1754567680 | 3835088 | 25200／18000 |
| terminal | wisig | 9000 | 3334.90 | 494218240 | 3835088 | 52604／144000 |
| feedback | lora | 9000 | 3643.27 | 1754567680 | 3835088 | 25200／18000 |
| feedback | wisig | 9000 | 3279.84 | 494218240 | 3835088 | 52604／144000 |

单包测速使用同一合法源 U 包，每条路径预热 10 次、同步测量 100 次。测量包含输入转换和传输，不含文件读取、权重装载或信号生成。

| 数据集 | 臂 | GPU | G 中位数／P95 | G＋F 中位数／P95 |
| --- | --- | --- | ---: | ---: |
| lora | terminal | NVIDIA GeForce RTX 3090 | 71.298／82.795 ms | 102.829／123.614 ms |
| lora | feedback | NVIDIA GeForce RTX 3090 | 68.993／93.128 ms | 102.555／128.867 ms |
| wisig | terminal | NVIDIA GeForce RTX 3090 | 69.485／121.054 ms | 88.949／145.298 ms |
| wisig | feedback | NVIDIA GeForce RTX 3090 | 69.820／126.334 ms | 91.738／156.590 ms |

## 各臂与匹配对照

### terminal

训练 `20261130-phase1-unified-phase-terminal-train-s2026113057-r02`，预测 `20261130-phase1-unified-phase-terminal-formal-s2026113057-r02`。

#### lora

Historical Full and this task's b200_2 positions 0..1199 were exposed.
LoRa original fixed DURA v1 checkpoint under LoRa contract unavailable

**all_registered**

30,000 个物理包。

| 视图 | 候选 | 对照 | 对照准确率 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| clean | 91.9033% | real_gain | 95.5467% | 291 | 1384 | -1093 | -3.6433 [-3.9001, -3.3800] |
| practical_high | 36.3633% | real_gain | 92.9000% | 523 | 17484 | -16961 | -56.5367 [-57.1002, -55.9731] |
| practical_mid | 34.4900% | real_gain | 89.0100% | 762 | 17118 | -16356 | -54.5200 [-55.1568, -53.8798] |
| practical_low_suburban | 32.9633% | real_gain | 84.8667% | 957 | 16528 | -15571 | -51.9033 [-52.5305, -51.2933] |
| practical_high_urban | 34.7667% | real_gain | 89.7733% | 662 | 17164 | -16502 | -55.0067 [-55.6302, -54.4098] |
| practical_mid_urban | 28.7200% | real_gain | 75.1133% | 1351 | 15269 | -13918 | -46.3933 [-47.0033, -45.7529] |
| practical_low_urban | 24.8100% | real_gain | 62.1167% | 1830 | 13022 | -11192 | -37.3067 [-37.9533, -36.6033] |
| six_scene | 32.0189% | real_gain | 82.2967% | 6085 | 96585 | -90500 | -50.2778 [-50.5901, -49.9189] |

六景均值、低城区和 clean 均达到各自最强对照：否。

| 分组 | ID | 指标 | 对照 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | b200_2 | six_scene | real_gain | 2000 | 351 | 6681 | -52.7500 |
| by_receiver | b200_2 | practical_low_urban | real_gain | 2000 | 132 | 862 | -36.5000 |
| by_receiver | b200_2 | clean | real_gain | 2000 | 1 | 102 | -5.0500 |
| by_receiver | b200_mini_2 | six_scene | real_gain | 2000 | 330 | 6602 | -52.2667 |
| by_receiver | b200_mini_2 | practical_low_urban | real_gain | 2000 | 133 | 852 | -35.9500 |
| by_receiver | b200_mini_2 | clean | real_gain | 2000 | 1 | 78 | -3.8500 |
| by_receiver | b210_2 | six_scene | real_gain | 2000 | 377 | 6622 | -52.0417 |
| by_receiver | b210_2 | practical_low_urban | real_gain | 2000 | 133 | 859 | -36.3000 |
| by_receiver | b210_2 | clean | real_gain | 2000 | 0 | 84 | -4.2000 |
| by_receiver | n210_1 | six_scene | real_gain | 2000 | 456 | 6314 | -48.8167 |
| by_receiver | n210_1 | practical_low_urban | real_gain | 2000 | 121 | 835 | -35.7000 |
| by_receiver | n210_1 | clean | real_gain | 2000 | 0 | 120 | -6.0000 |
| by_receiver | n210_2 | six_scene | real_gain | 2000 | 522 | 6368 | -48.7167 |
| by_receiver | n210_2 | practical_low_urban | real_gain | 2000 | 136 | 836 | -35.0000 |
| by_receiver | n210_2 | clean | real_gain | 2000 | 2 | 106 | -5.2000 |
| by_receiver | n210_3 | six_scene | real_gain | 2000 | 343 | 6406 | -50.5250 |
| by_receiver | n210_3 | practical_low_urban | real_gain | 2000 | 109 | 844 | -36.7500 |
| by_receiver | n210_3 | clean | real_gain | 2000 | 1 | 158 | -7.8500 |
| by_receiver | pluto_2 | six_scene | real_gain | 2000 | 379 | 6229 | -48.7500 |
| by_receiver | pluto_2 | practical_low_urban | real_gain | 2000 | 118 | 864 | -37.3000 |
| by_receiver | rtl_2 | six_scene | real_gain | 2000 | 490 | 6207 | -47.6417 |
| by_receiver | rtl_2 | practical_low_urban | real_gain | 2000 | 137 | 866 | -36.4500 |
| by_receiver | rtl_2 | clean | real_gain | 2000 | 26 | 71 | -2.2500 |
| by_receiver | rtl_3 | six_scene | real_gain | 2000 | 414 | 6265 | -48.7583 |
| by_receiver | rtl_3 | practical_low_urban | real_gain | 2000 | 114 | 843 | -36.4500 |
| by_receiver | rtl_3 | clean | real_gain | 2000 | 40 | 99 | -2.9500 |
| by_receiver | rtl_4 | six_scene | real_gain | 2000 | 374 | 6429 | -50.4583 |
| by_receiver | rtl_4 | practical_low_urban | real_gain | 2000 | 111 | 881 | -38.5000 |
| by_receiver | rtl_4 | clean | real_gain | 2000 | 41 | 75 | -1.7000 |
| by_receiver | rtl_5 | six_scene | real_gain | 2000 | 384 | 6337 | -49.6083 |
| by_receiver | rtl_5 | practical_low_urban | real_gain | 2000 | 124 | 872 | -37.4000 |
| by_receiver | rtl_5 | clean | real_gain | 2000 | 36 | 62 | -1.3000 |
| by_receiver | rtl_6 | six_scene | real_gain | 2000 | 432 | 6508 | -50.6333 |
| by_receiver | rtl_6 | practical_low_urban | real_gain | 2000 | 129 | 865 | -36.8000 |
| by_receiver | rtl_6 | clean | real_gain | 2000 | 20 | 95 | -3.7500 |
| by_receiver | rtl_7 | six_scene | real_gain | 2000 | 446 | 6523 | -50.6417 |
| by_receiver | rtl_7 | practical_low_urban | real_gain | 2000 | 115 | 883 | -38.4000 |
| by_receiver | rtl_7 | clean | real_gain | 2000 | 18 | 83 | -3.2500 |
| by_receiver | rtl_8 | six_scene | real_gain | 2000 | 401 | 6587 | -51.5500 |
| by_receiver | rtl_8 | practical_low_urban | real_gain | 2000 | 110 | 915 | -40.2500 |
| by_receiver | rtl_8 | clean | real_gain | 2000 | 28 | 83 | -2.7500 |
| by_receiver | rtl_9 | six_scene | real_gain | 2000 | 386 | 6507 | -51.0083 |
| by_receiver | rtl_9 | practical_low_urban | real_gain | 2000 | 108 | 945 | -41.8500 |
| by_receiver | rtl_9 | clean | real_gain | 2000 | 13 | 110 | -4.8500 |
| by_transmitter | 31（索引 0） | six_scene | real_gain | 3000 | 1886 | 6389 | -25.0167 |
| by_transmitter | 31（索引 0） | practical_low_urban | real_gain | 3000 | 662 | 746 | -2.8000 |
| by_transmitter | 32（索引 1） | six_scene | real_gain | 3000 | 955 | 9279 | -46.2444 |
| by_transmitter | 32（索引 1） | practical_low_urban | real_gain | 3000 | 273 | 1049 | -25.8667 |
| by_transmitter | 32（索引 1） | clean | real_gain | 3000 | 81 | 192 | -3.7000 |
| by_transmitter | 33（索引 2） | six_scene | real_gain | 3000 | 227 | 12588 | -68.6722 |
| by_transmitter | 33（索引 2） | practical_low_urban | real_gain | 3000 | 57 | 1674 | -53.9000 |
| by_transmitter | 33（索引 2） | clean | real_gain | 3000 | 15 | 287 | -9.0667 |
| by_transmitter | 34（索引 3） | six_scene | real_gain | 3000 | 231 | 11009 | -59.8778 |
| by_transmitter | 34（索引 3） | practical_low_urban | real_gain | 3000 | 55 | 1113 | -35.2667 |
| by_transmitter | 34（索引 3） | clean | real_gain | 3000 | 17 | 107 | -3.0000 |
| by_transmitter | 35（索引 4） | six_scene | real_gain | 3000 | 413 | 11339 | -60.7000 |
| by_transmitter | 35（索引 4） | practical_low_urban | real_gain | 3000 | 123 | 1402 | -42.6333 |
| by_transmitter | 35（索引 4） | clean | real_gain | 3000 | 55 | 175 | -4.0000 |
| by_transmitter | 36（索引 5） | six_scene | real_gain | 3000 | 389 | 5657 | -29.2667 |
| by_transmitter | 36（索引 5） | practical_low_urban | real_gain | 3000 | 199 | 964 | -25.5000 |
| by_transmitter | 37（索引 6） | six_scene | real_gain | 3000 | 132 | 8590 | -46.9889 |
| by_transmitter | 37（索引 6） | practical_low_urban | real_gain | 3000 | 39 | 1472 | -47.7667 |
| by_transmitter | 38（索引 7） | six_scene | real_gain | 3000 | 1484 | 7297 | -32.2944 |
| by_transmitter | 38（索引 7） | practical_low_urban | real_gain | 3000 | 266 | 1071 | -26.8333 |
| by_transmitter | 38（索引 7） | clean | real_gain | 3000 | 5 | 580 | -19.1667 |
| by_transmitter | 39（索引 8） | six_scene | real_gain | 3000 | 223 | 11057 | -60.1889 |
| by_transmitter | 39（索引 8） | practical_low_urban | real_gain | 3000 | 76 | 1731 | -55.1667 |
| by_transmitter | 40（索引 9） | six_scene | real_gain | 3000 | 145 | 13380 | -73.5278 |
| by_transmitter | 40（索引 9） | practical_low_urban | real_gain | 3000 | 80 | 1800 | -57.3333 |

**development_excluded**

28,800 个物理包。

| 视图 | 候选 | 对照 | 对照准确率 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| clean | 91.7812% | real_gain | 95.3611% | 291 | 1322 | -1031 | -3.5799 [-3.8473, -3.3160] |
| practical_high | 36.4062% | real_gain | 92.6979% | 515 | 16727 | -16212 | -56.2917 [-56.8821, -55.6839] |
| practical_mid | 34.5521% | real_gain | 88.8542% | 743 | 16382 | -15639 | -54.3021 [-54.9376, -53.6907] |
| practical_low_suburban | 33.0069% | real_gain | 84.8160% | 925 | 15846 | -14921 | -51.8090 [-52.4411, -51.1352] |
| practical_high_urban | 34.7847% | real_gain | 89.6007% | 647 | 16434 | -15787 | -54.8160 [-55.4793, -54.2014] |
| practical_mid_urban | 28.7639% | real_gain | 75.1389% | 1305 | 14661 | -13356 | -46.3750 [-47.0104, -45.7222] |
| practical_low_urban | 24.8160% | real_gain | 62.1944% | 1752 | 12517 | -10765 | -37.3785 [-38.0835, -36.6875] |
| six_scene | 32.0550% | real_gain | 82.2170% | 5887 | 92567 | -86680 | -50.1620 [-50.4886, -49.8193] |

六景均值、低城区和 clean 均达到各自最强对照：否。

| 分组 | ID | 指标 | 对照 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | b200_2 | six_scene | real_gain | 800 | 153 | 2663 | -52.2917 |
| by_receiver | b200_2 | practical_low_urban | real_gain | 800 | 54 | 357 | -37.8750 |
| by_receiver | b200_2 | clean | real_gain | 800 | 1 | 40 | -4.8750 |
| by_receiver | b200_mini_2 | six_scene | real_gain | 2000 | 330 | 6602 | -52.2667 |
| by_receiver | b200_mini_2 | practical_low_urban | real_gain | 2000 | 133 | 852 | -35.9500 |
| by_receiver | b200_mini_2 | clean | real_gain | 2000 | 1 | 78 | -3.8500 |
| by_receiver | b210_2 | six_scene | real_gain | 2000 | 377 | 6622 | -52.0417 |
| by_receiver | b210_2 | practical_low_urban | real_gain | 2000 | 133 | 859 | -36.3000 |
| by_receiver | b210_2 | clean | real_gain | 2000 | 0 | 84 | -4.2000 |
| by_receiver | n210_1 | six_scene | real_gain | 2000 | 456 | 6314 | -48.8167 |
| by_receiver | n210_1 | practical_low_urban | real_gain | 2000 | 121 | 835 | -35.7000 |
| by_receiver | n210_1 | clean | real_gain | 2000 | 0 | 120 | -6.0000 |
| by_receiver | n210_2 | six_scene | real_gain | 2000 | 522 | 6368 | -48.7167 |
| by_receiver | n210_2 | practical_low_urban | real_gain | 2000 | 136 | 836 | -35.0000 |
| by_receiver | n210_2 | clean | real_gain | 2000 | 2 | 106 | -5.2000 |
| by_receiver | n210_3 | six_scene | real_gain | 2000 | 343 | 6406 | -50.5250 |
| by_receiver | n210_3 | practical_low_urban | real_gain | 2000 | 109 | 844 | -36.7500 |
| by_receiver | n210_3 | clean | real_gain | 2000 | 1 | 158 | -7.8500 |
| by_receiver | pluto_2 | six_scene | real_gain | 2000 | 379 | 6229 | -48.7500 |
| by_receiver | pluto_2 | practical_low_urban | real_gain | 2000 | 118 | 864 | -37.3000 |
| by_receiver | rtl_2 | six_scene | real_gain | 2000 | 490 | 6207 | -47.6417 |
| by_receiver | rtl_2 | practical_low_urban | real_gain | 2000 | 137 | 866 | -36.4500 |
| by_receiver | rtl_2 | clean | real_gain | 2000 | 26 | 71 | -2.2500 |
| by_receiver | rtl_3 | six_scene | real_gain | 2000 | 414 | 6265 | -48.7583 |
| by_receiver | rtl_3 | practical_low_urban | real_gain | 2000 | 114 | 843 | -36.4500 |
| by_receiver | rtl_3 | clean | real_gain | 2000 | 40 | 99 | -2.9500 |
| by_receiver | rtl_4 | six_scene | real_gain | 2000 | 374 | 6429 | -50.4583 |
| by_receiver | rtl_4 | practical_low_urban | real_gain | 2000 | 111 | 881 | -38.5000 |
| by_receiver | rtl_4 | clean | real_gain | 2000 | 41 | 75 | -1.7000 |
| by_receiver | rtl_5 | six_scene | real_gain | 2000 | 384 | 6337 | -49.6083 |
| by_receiver | rtl_5 | practical_low_urban | real_gain | 2000 | 124 | 872 | -37.4000 |
| by_receiver | rtl_5 | clean | real_gain | 2000 | 36 | 62 | -1.3000 |
| by_receiver | rtl_6 | six_scene | real_gain | 2000 | 432 | 6508 | -50.6333 |
| by_receiver | rtl_6 | practical_low_urban | real_gain | 2000 | 129 | 865 | -36.8000 |
| by_receiver | rtl_6 | clean | real_gain | 2000 | 20 | 95 | -3.7500 |
| by_receiver | rtl_7 | six_scene | real_gain | 2000 | 446 | 6523 | -50.6417 |
| by_receiver | rtl_7 | practical_low_urban | real_gain | 2000 | 115 | 883 | -38.4000 |
| by_receiver | rtl_7 | clean | real_gain | 2000 | 18 | 83 | -3.2500 |
| by_receiver | rtl_8 | six_scene | real_gain | 2000 | 401 | 6587 | -51.5500 |
| by_receiver | rtl_8 | practical_low_urban | real_gain | 2000 | 110 | 915 | -40.2500 |
| by_receiver | rtl_8 | clean | real_gain | 2000 | 28 | 83 | -2.7500 |
| by_receiver | rtl_9 | six_scene | real_gain | 2000 | 386 | 6507 | -51.0083 |
| by_receiver | rtl_9 | practical_low_urban | real_gain | 2000 | 108 | 945 | -41.8500 |
| by_receiver | rtl_9 | clean | real_gain | 2000 | 13 | 110 | -4.8500 |
| by_transmitter | 31（索引 0） | six_scene | real_gain | 2879 | 1813 | 6101 | -24.8234 |
| by_transmitter | 31（索引 0） | practical_low_urban | real_gain | 2879 | 631 | 713 | -2.8482 |
| by_transmitter | 32（索引 1） | six_scene | real_gain | 2879 | 931 | 8861 | -45.9071 |
| by_transmitter | 32（索引 1） | practical_low_urban | real_gain | 2879 | 262 | 1004 | -25.7728 |
| by_transmitter | 32（索引 1） | clean | real_gain | 2879 | 81 | 192 | -3.8555 |
| by_transmitter | 33（索引 2） | six_scene | real_gain | 2886 | 216 | 12110 | -68.6879 |
| by_transmitter | 33（索引 2） | practical_low_urban | real_gain | 2886 | 54 | 1612 | -53.9848 |
| by_transmitter | 33（索引 2） | clean | real_gain | 2886 | 15 | 283 | -9.2862 |
| by_transmitter | 34（索引 3） | six_scene | real_gain | 2890 | 224 | 10611 | -59.9020 |
| by_transmitter | 34（索引 3） | practical_low_urban | real_gain | 2890 | 54 | 1082 | -35.5709 |
| by_transmitter | 34（索引 3） | clean | real_gain | 2890 | 17 | 107 | -3.1142 |
| by_transmitter | 35（索引 4） | six_scene | real_gain | 2878 | 396 | 10862 | -60.6092 |
| by_transmitter | 35（索引 4） | practical_low_urban | real_gain | 2878 | 118 | 1347 | -42.7033 |
| by_transmitter | 35（索引 4） | clean | real_gain | 2878 | 55 | 156 | -3.5094 |
| by_transmitter | 36（索引 5） | six_scene | real_gain | 2880 | 358 | 5372 | -29.0162 |
| by_transmitter | 36（索引 5） | practical_low_urban | real_gain | 2880 | 186 | 930 | -25.8333 |
| by_transmitter | 37（索引 6） | six_scene | real_gain | 2882 | 127 | 8322 | -47.3919 |
| by_transmitter | 37（索引 6） | practical_low_urban | real_gain | 2882 | 37 | 1422 | -48.0569 |
| by_transmitter | 38（索引 7） | six_scene | real_gain | 2874 | 1466 | 6945 | -31.7734 |
| by_transmitter | 38（索引 7） | practical_low_urban | real_gain | 2874 | 259 | 1027 | -26.7223 |
| by_transmitter | 38（索引 7） | clean | real_gain | 2874 | 5 | 543 | -18.7196 |
| by_transmitter | 39（索引 8） | six_scene | real_gain | 2866 | 215 | 10500 | -59.8104 |
| by_transmitter | 39（索引 8） | practical_low_urban | real_gain | 2866 | 73 | 1647 | -54.9197 |
| by_transmitter | 40（索引 9） | six_scene | real_gain | 2886 | 141 | 12883 | -73.5851 |
| by_transmitter | 40（索引 9） | practical_low_urban | real_gain | 2886 | 78 | 1733 | -57.3458 |

#### wisig

Historical Main and truth were exposed; prior shared pilot physical IDs are excluded in the subset.

**all_registered**

168,000 个物理包。

| 视图 | 候选 | 对照 | 对照准确率 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| clean | 86.4738% | dura_v1 | 86.6155% | 291 | 529 | -238 | -0.1417 [-0.1750, -0.1095] |
| practical_high | 52.2875% | dura_v1 | 84.3446% | 7704 | 61560 | -53856 | -32.0571 [-32.3107, -31.7797] |
| practical_mid | 46.7780% | dura_v1 | 83.0173% | 7833 | 68715 | -60882 | -36.2393 [-36.5049, -35.9915] |
| practical_low_suburban | 41.8440% | dura_v1 | 81.3196% | 7995 | 74314 | -66319 | -39.4756 [-39.7471, -39.2095] |
| practical_high_urban | 49.8268% | dura_v1 | 83.0494% | 7948 | 63762 | -55814 | -33.2226 [-33.4756, -32.9694] |
| practical_mid_urban | 38.3554% | dura_v1 | 75.7208% | 9469 | 72243 | -62774 | -37.3655 [-37.6441, -37.0969] |
| practical_low_urban | 31.1917% | dura_v1 | 68.8089% | 11064 | 74261 | -63197 | -37.6173 [-37.8851, -37.3351] |
| six_scene | 43.3806% | dura_v1 | 79.3768% | 52013 | 414855 | -362842 | -35.9962 [-36.1728, -35.8143] |

六景均值、低城区和 clean 均达到各自最强对照：否。

| 分组 | ID | 指标 | 对照 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | 1-1 | six_scene | dura_v1 | 24000 | 12244 | 44963 | -22.7215 |
| by_receiver | 1-1 | practical_low_urban | dura_v1 | 24000 | 2031 | 9662 | -31.7958 |
| by_receiver | 14-7 | six_scene | dura_v1 | 24000 | 6029 | 78856 | -50.5743 |
| by_receiver | 14-7 | practical_low_urban | dura_v1 | 24000 | 1614 | 11786 | -42.3833 |
| by_receiver | 2-1 | six_scene | dura_v1 | 24000 | 5280 | 67571 | -43.2576 |
| by_receiver | 2-1 | practical_low_urban | dura_v1 | 24000 | 1523 | 11367 | -41.0167 |
| by_receiver | 20-1 | six_scene | dura_v1 | 24000 | 5529 | 57306 | -35.9562 |
| by_receiver | 20-1 | practical_low_urban | dura_v1 | 24000 | 1352 | 9968 | -35.9000 |
| by_receiver | 7-14 | six_scene | dura_v1 | 24000 | 3900 | 66068 | -43.1722 |
| by_receiver | 7-14 | practical_low_urban | dura_v1 | 24000 | 1327 | 10922 | -39.9792 |
| by_receiver | 7-7 | six_scene | dura_v1 | 24000 | 15615 | 40716 | -17.4312 |
| by_receiver | 7-7 | practical_low_urban | dura_v1 | 24000 | 2432 | 9308 | -28.6500 |
| by_receiver | 8-8 | six_scene | dura_v1 | 24000 | 3416 | 59375 | -38.8604 |
| by_receiver | 8-8 | practical_low_urban | dura_v1 | 24000 | 785 | 11248 | -43.5958 |
| by_transmitter | 14-10（索引 0） | six_scene | dura_v1 | 28000 | 227 | 122525 | -72.7964 |
| by_transmitter | 14-10（索引 0） | practical_low_urban | dura_v1 | 28000 | 53 | 20363 | -72.5357 |
| by_transmitter | 14-7（索引 1） | six_scene | dura_v1 | 28000 | 12289 | 69974 | -34.3363 |
| by_transmitter | 14-7（索引 1） | practical_low_urban | dura_v1 | 28000 | 1601 | 10152 | -30.5393 |
| by_transmitter | 20-15（索引 2） | six_scene | dura_v1 | 28000 | 8298 | 66166 | -34.4452 |
| by_transmitter | 20-15（索引 2） | practical_low_urban | dura_v1 | 28000 | 888 | 14257 | -47.7464 |
| by_transmitter | 20-19（索引 3） | six_scene | dura_v1 | 28000 | 24760 | 59386 | -20.6107 |
| by_transmitter | 20-19（索引 3） | practical_low_urban | dura_v1 | 28000 | 5227 | 8969 | -13.3643 |
| by_transmitter | 6-15（索引 4） | six_scene | dura_v1 | 28000 | 372 | 20657 | -12.0744 |
| by_transmitter | 6-15（索引 4） | practical_low_urban | dura_v1 | 28000 | 226 | 9867 | -34.4321 |
| by_transmitter | 8-20（索引 5） | six_scene | dura_v1 | 28000 | 6067 | 76147 | -41.7143 |
| by_transmitter | 8-20（索引 5） | practical_low_urban | dura_v1 | 28000 | 3069 | 10653 | -27.0857 |

**development_excluded**

154,032 个物理包。

| 视图 | 候选 | 对照 | 对照准确率 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| clean | 86.1769% | dura_v1 | 86.3223% | 270 | 494 | -224 | -0.1454 [-0.1798, -0.1117] |
| practical_high | 52.3891% | dura_v1 | 84.0585% | 7145 | 55926 | -48781 | -31.6694 [-31.9208, -31.4188] |
| practical_mid | 46.9669% | dura_v1 | 82.7400% | 7267 | 62369 | -55102 | -35.7731 [-36.0334, -35.4977] |
| practical_low_suburban | 42.0315% | dura_v1 | 81.0072% | 7469 | 67504 | -60035 | -38.9757 [-39.2562, -38.6900] |
| practical_high_urban | 49.9942% | dura_v1 | 82.7640% | 7381 | 57857 | -50476 | -32.7698 [-33.0244, -32.4995] |
| practical_mid_urban | 38.5803% | dura_v1 | 75.4285% | 8845 | 65603 | -56758 | -36.8482 [-37.1599, -36.5307] |
| practical_low_urban | 31.4655% | dura_v1 | 68.5384% | 10302 | 67406 | -57104 | -37.0728 [-37.3747, -36.7735] |
| six_scene | 43.5712% | dura_v1 | 79.0894% | 48409 | 376665 | -328256 | -35.5182 [-35.7055, -35.3275] |

六景均值、低城区和 clean 均达到各自最强对照：否。

| 分组 | ID | 指标 | 对照 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | 1-1 | six_scene | dura_v1 | 20451 | 11372 | 34075 | -18.5019 |
| by_receiver | 1-1 | practical_low_urban | dura_v1 | 20451 | 1902 | 7513 | -27.4363 |
| by_receiver | 14-7 | six_scene | dura_v1 | 22261 | 5750 | 72865 | -50.2486 |
| by_receiver | 14-7 | practical_low_urban | dura_v1 | 22261 | 1518 | 10884 | -42.0736 |
| by_receiver | 2-1 | six_scene | dura_v1 | 22268 | 4900 | 62803 | -43.3380 |
| by_receiver | 2-1 | practical_low_urban | dura_v1 | 22268 | 1422 | 10568 | -41.0724 |
| by_receiver | 20-1 | six_scene | dura_v1 | 22264 | 5094 | 52960 | -35.8321 |
| by_receiver | 20-1 | practical_low_urban | dura_v1 | 22264 | 1261 | 9241 | -35.8426 |
| by_receiver | 7-14 | six_scene | dura_v1 | 22260 | 3631 | 61318 | -43.1918 |
| by_receiver | 7-14 | practical_low_urban | dura_v1 | 22260 | 1225 | 10129 | -40.0000 |
| by_receiver | 7-7 | six_scene | dura_v1 | 22265 | 14510 | 37861 | -17.4796 |
| by_receiver | 7-7 | practical_low_urban | dura_v1 | 22265 | 2250 | 8676 | -28.8614 |
| by_receiver | 8-8 | six_scene | dura_v1 | 22263 | 3152 | 54783 | -38.6523 |
| by_receiver | 8-8 | practical_low_urban | dura_v1 | 22263 | 724 | 10395 | -43.4398 |
| by_transmitter | 14-10（索引 0） | six_scene | dura_v1 | 24163 | 217 | 106179 | -73.0883 |
| by_transmitter | 14-10（索引 0） | practical_low_urban | dura_v1 | 24163 | 51 | 17466 | -72.0730 |
| by_transmitter | 14-7（索引 1） | six_scene | dura_v1 | 25977 | 11397 | 64638 | -34.1591 |
| by_transmitter | 14-7（索引 1） | practical_low_urban | dura_v1 | 25977 | 1495 | 9418 | -30.5001 |
| by_transmitter | 20-15（索引 2） | six_scene | dura_v1 | 25972 | 7777 | 61171 | -34.2638 |
| by_transmitter | 20-15（索引 2） | practical_low_urban | dura_v1 | 25972 | 838 | 13211 | -47.6398 |
| by_transmitter | 20-19（索引 3） | six_scene | dura_v1 | 25977 | 22985 | 54987 | -20.5323 |
| by_transmitter | 20-19（索引 3） | practical_low_urban | dura_v1 | 25977 | 4841 | 8299 | -13.3118 |
| by_transmitter | 6-15（索引 4） | six_scene | dura_v1 | 25972 | 350 | 19153 | -12.0662 |
| by_transmitter | 6-15（索引 4） | practical_low_urban | dura_v1 | 25972 | 214 | 9158 | -34.4371 |
| by_transmitter | 8-20（索引 5） | six_scene | dura_v1 | 25971 | 5683 | 70537 | -41.6195 |
| by_transmitter | 8-20（索引 5） | practical_low_urban | dura_v1 | 25971 | 2863 | 9854 | -26.9185 |

### feedback

训练 `20261130-phase1-unified-phase-feedback-train-s2026113057-r02`，预测 `20261130-phase1-unified-phase-feedback-formal-s2026113057-r02`。

#### lora

Historical Full and this task's b200_2 positions 0..1199 were exposed.
LoRa original fixed DURA v1 checkpoint under LoRa contract unavailable

**all_registered**

30,000 个物理包。

| 视图 | 候选 | 对照 | 对照准确率 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| clean | 93.2167% | real_gain | 95.5467% | 331 | 1030 | -699 | -2.3300 [-2.5767, -2.0899] |
| practical_high | 36.4367% | real_gain | 92.9000% | 520 | 17459 | -16939 | -56.4633 [-57.0167, -55.8732] |
| practical_mid | 34.0333% | real_gain | 89.0100% | 755 | 17248 | -16493 | -54.9767 [-55.6135, -54.3400] |
| practical_low_suburban | 32.6567% | real_gain | 84.8667% | 963 | 16626 | -15663 | -52.2100 [-52.8267, -51.5632] |
| practical_high_urban | 34.5400% | real_gain | 89.7733% | 641 | 17211 | -16570 | -55.2333 [-55.8269, -54.6367] |
| practical_mid_urban | 28.4933% | real_gain | 75.1133% | 1317 | 15303 | -13986 | -46.6200 [-47.2567, -45.9862] |
| practical_low_urban | 24.2667% | real_gain | 62.1167% | 1814 | 13169 | -11355 | -37.8500 [-38.4968, -37.1432] |
| six_scene | 31.7378% | real_gain | 82.2967% | 6010 | 97016 | -91006 | -50.5589 [-50.8750, -50.2054] |

六景均值、低城区和 clean 均达到各自最强对照：否。

| 分组 | ID | 指标 | 对照 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | b200_2 | six_scene | real_gain | 2000 | 357 | 6803 | -53.7167 |
| by_receiver | b200_2 | practical_low_urban | real_gain | 2000 | 141 | 885 | -37.2000 |
| by_receiver | b200_2 | clean | real_gain | 2000 | 1 | 33 | -1.6000 |
| by_receiver | b200_mini_2 | six_scene | real_gain | 2000 | 319 | 6717 | -53.3167 |
| by_receiver | b200_mini_2 | practical_low_urban | real_gain | 2000 | 132 | 861 | -36.4500 |
| by_receiver | b200_mini_2 | clean | real_gain | 2000 | 2 | 46 | -2.2000 |
| by_receiver | b210_2 | six_scene | real_gain | 2000 | 398 | 6614 | -51.8000 |
| by_receiver | b210_2 | practical_low_urban | real_gain | 2000 | 144 | 873 | -36.4500 |
| by_receiver | b210_2 | clean | real_gain | 2000 | 0 | 44 | -2.2000 |
| by_receiver | n210_1 | six_scene | real_gain | 2000 | 449 | 6345 | -49.1333 |
| by_receiver | n210_1 | practical_low_urban | real_gain | 2000 | 126 | 829 | -35.1500 |
| by_receiver | n210_1 | clean | real_gain | 2000 | 1 | 107 | -5.3000 |
| by_receiver | n210_2 | six_scene | real_gain | 2000 | 506 | 6388 | -49.0167 |
| by_receiver | n210_2 | practical_low_urban | real_gain | 2000 | 130 | 854 | -36.2000 |
| by_receiver | n210_2 | clean | real_gain | 2000 | 4 | 90 | -4.3000 |
| by_receiver | n210_3 | six_scene | real_gain | 2000 | 321 | 6506 | -51.5417 |
| by_receiver | n210_3 | practical_low_urban | real_gain | 2000 | 106 | 858 | -37.6000 |
| by_receiver | n210_3 | clean | real_gain | 2000 | 0 | 141 | -7.0500 |
| by_receiver | pluto_2 | six_scene | real_gain | 2000 | 369 | 6192 | -48.5250 |
| by_receiver | pluto_2 | practical_low_urban | real_gain | 2000 | 121 | 880 | -37.9500 |
| by_receiver | rtl_2 | six_scene | real_gain | 2000 | 462 | 6290 | -48.5667 |
| by_receiver | rtl_2 | practical_low_urban | real_gain | 2000 | 122 | 891 | -38.4500 |
| by_receiver | rtl_3 | six_scene | real_gain | 2000 | 405 | 6183 | -48.1500 |
| by_receiver | rtl_3 | practical_low_urban | real_gain | 2000 | 108 | 838 | -36.5000 |
| by_receiver | rtl_4 | six_scene | real_gain | 2000 | 364 | 6478 | -50.9500 |
| by_receiver | rtl_4 | practical_low_urban | real_gain | 2000 | 113 | 910 | -39.8500 |
| by_receiver | rtl_5 | six_scene | real_gain | 2000 | 381 | 6401 | -50.1667 |
| by_receiver | rtl_5 | practical_low_urban | real_gain | 2000 | 114 | 881 | -38.3500 |
| by_receiver | rtl_6 | six_scene | real_gain | 2000 | 444 | 6454 | -50.0833 |
| by_receiver | rtl_6 | practical_low_urban | real_gain | 2000 | 134 | 869 | -36.7500 |
| by_receiver | rtl_6 | clean | real_gain | 2000 | 24 | 89 | -3.2500 |
| by_receiver | rtl_7 | six_scene | real_gain | 2000 | 449 | 6503 | -50.4500 |
| by_receiver | rtl_7 | practical_low_urban | real_gain | 2000 | 107 | 881 | -38.7000 |
| by_receiver | rtl_7 | clean | real_gain | 2000 | 24 | 89 | -3.2500 |
| by_receiver | rtl_8 | six_scene | real_gain | 2000 | 396 | 6583 | -51.5583 |
| by_receiver | rtl_8 | practical_low_urban | real_gain | 2000 | 102 | 922 | -41.0000 |
| by_receiver | rtl_8 | clean | real_gain | 2000 | 24 | 86 | -3.1000 |
| by_receiver | rtl_9 | six_scene | real_gain | 2000 | 390 | 6559 | -51.4083 |
| by_receiver | rtl_9 | practical_low_urban | real_gain | 2000 | 114 | 937 | -41.1500 |
| by_receiver | rtl_9 | clean | real_gain | 2000 | 20 | 85 | -3.2500 |
| by_transmitter | 31（索引 0） | six_scene | real_gain | 3000 | 2037 | 5741 | -20.5778 |
| by_transmitter | 32（索引 1） | six_scene | real_gain | 3000 | 918 | 9303 | -46.5833 |
| by_transmitter | 32（索引 1） | practical_low_urban | real_gain | 3000 | 269 | 1101 | -27.7333 |
| by_transmitter | 32（索引 1） | clean | real_gain | 3000 | 64 | 498 | -14.4667 |
| by_transmitter | 33（索引 2） | six_scene | real_gain | 3000 | 222 | 12441 | -67.8833 |
| by_transmitter | 33（索引 2） | practical_low_urban | real_gain | 3000 | 58 | 1655 | -53.2333 |
| by_transmitter | 33（索引 2） | clean | real_gain | 3000 | 22 | 96 | -2.4667 |
| by_transmitter | 34（索引 3） | six_scene | real_gain | 3000 | 236 | 10938 | -59.4556 |
| by_transmitter | 34（索引 3） | practical_low_urban | real_gain | 3000 | 57 | 1102 | -34.8333 |
| by_transmitter | 35（索引 4） | six_scene | real_gain | 3000 | 386 | 11353 | -60.9278 |
| by_transmitter | 35（索引 4） | practical_low_urban | real_gain | 3000 | 118 | 1400 | -42.7333 |
| by_transmitter | 36（索引 5） | six_scene | real_gain | 3000 | 386 | 5481 | -28.3056 |
| by_transmitter | 36（索引 5） | practical_low_urban | real_gain | 3000 | 189 | 952 | -25.4333 |
| by_transmitter | 37（索引 6） | six_scene | real_gain | 3000 | 124 | 8941 | -48.9833 |
| by_transmitter | 37（索引 6） | practical_low_urban | real_gain | 3000 | 36 | 1537 | -50.0333 |
| by_transmitter | 38（索引 7） | six_scene | real_gain | 3000 | 1371 | 7958 | -36.5944 |
| by_transmitter | 38（索引 7） | practical_low_urban | real_gain | 3000 | 239 | 1183 | -31.4667 |
| by_transmitter | 38（索引 7） | clean | real_gain | 3000 | 32 | 319 | -9.5667 |
| by_transmitter | 39（索引 8） | six_scene | real_gain | 3000 | 216 | 10883 | -59.2611 |
| by_transmitter | 39（索引 8） | practical_low_urban | real_gain | 3000 | 70 | 1717 | -54.9000 |
| by_transmitter | 40（索引 9） | six_scene | real_gain | 3000 | 114 | 13977 | -77.0167 |
| by_transmitter | 40（索引 9） | practical_low_urban | real_gain | 3000 | 67 | 1861 | -59.8000 |

**development_excluded**

28,800 个物理包。

| 视图 | 候选 | 对照 | 对照准确率 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| clean | 93.0000% | real_gain | 95.3611% | 331 | 1011 | -680 | -2.3611 [-2.5973, -2.1111] |
| practical_high | 36.5000% | real_gain | 92.6979% | 512 | 16697 | -16185 | -56.1979 [-56.7779, -55.6039] |
| practical_mid | 34.1181% | real_gain | 88.8542% | 739 | 16503 | -15764 | -54.7361 [-55.4167, -54.1145] |
| practical_low_suburban | 32.7292% | real_gain | 84.8160% | 932 | 15933 | -15001 | -52.0868 [-52.7327, -51.4060] |
| practical_high_urban | 34.5729% | real_gain | 89.6007% | 622 | 16470 | -15848 | -55.0278 [-55.6495, -54.4131] |
| practical_mid_urban | 28.4826% | real_gain | 75.1389% | 1264 | 14701 | -13437 | -46.6562 [-47.3233, -46.0035] |
| practical_low_urban | 24.2847% | real_gain | 62.1944% | 1734 | 12652 | -10918 | -37.9097 [-38.6042, -37.2325] |
| six_scene | 31.7812% | real_gain | 82.2170% | 5803 | 92956 | -87153 | -50.4358 [-50.8010, -50.0920] |

六景均值、低城区和 clean 均达到各自最强对照：否。

| 分组 | ID | 指标 | 对照 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | b200_2 | six_scene | real_gain | 800 | 150 | 2743 | -54.0208 |
| by_receiver | b200_2 | practical_low_urban | real_gain | 800 | 61 | 368 | -38.3750 |
| by_receiver | b200_2 | clean | real_gain | 800 | 1 | 14 | -1.6250 |
| by_receiver | b200_mini_2 | six_scene | real_gain | 2000 | 319 | 6717 | -53.3167 |
| by_receiver | b200_mini_2 | practical_low_urban | real_gain | 2000 | 132 | 861 | -36.4500 |
| by_receiver | b200_mini_2 | clean | real_gain | 2000 | 2 | 46 | -2.2000 |
| by_receiver | b210_2 | six_scene | real_gain | 2000 | 398 | 6614 | -51.8000 |
| by_receiver | b210_2 | practical_low_urban | real_gain | 2000 | 144 | 873 | -36.4500 |
| by_receiver | b210_2 | clean | real_gain | 2000 | 0 | 44 | -2.2000 |
| by_receiver | n210_1 | six_scene | real_gain | 2000 | 449 | 6345 | -49.1333 |
| by_receiver | n210_1 | practical_low_urban | real_gain | 2000 | 126 | 829 | -35.1500 |
| by_receiver | n210_1 | clean | real_gain | 2000 | 1 | 107 | -5.3000 |
| by_receiver | n210_2 | six_scene | real_gain | 2000 | 506 | 6388 | -49.0167 |
| by_receiver | n210_2 | practical_low_urban | real_gain | 2000 | 130 | 854 | -36.2000 |
| by_receiver | n210_2 | clean | real_gain | 2000 | 4 | 90 | -4.3000 |
| by_receiver | n210_3 | six_scene | real_gain | 2000 | 321 | 6506 | -51.5417 |
| by_receiver | n210_3 | practical_low_urban | real_gain | 2000 | 106 | 858 | -37.6000 |
| by_receiver | n210_3 | clean | real_gain | 2000 | 0 | 141 | -7.0500 |
| by_receiver | pluto_2 | six_scene | real_gain | 2000 | 369 | 6192 | -48.5250 |
| by_receiver | pluto_2 | practical_low_urban | real_gain | 2000 | 121 | 880 | -37.9500 |
| by_receiver | rtl_2 | six_scene | real_gain | 2000 | 462 | 6290 | -48.5667 |
| by_receiver | rtl_2 | practical_low_urban | real_gain | 2000 | 122 | 891 | -38.4500 |
| by_receiver | rtl_3 | six_scene | real_gain | 2000 | 405 | 6183 | -48.1500 |
| by_receiver | rtl_3 | practical_low_urban | real_gain | 2000 | 108 | 838 | -36.5000 |
| by_receiver | rtl_4 | six_scene | real_gain | 2000 | 364 | 6478 | -50.9500 |
| by_receiver | rtl_4 | practical_low_urban | real_gain | 2000 | 113 | 910 | -39.8500 |
| by_receiver | rtl_5 | six_scene | real_gain | 2000 | 381 | 6401 | -50.1667 |
| by_receiver | rtl_5 | practical_low_urban | real_gain | 2000 | 114 | 881 | -38.3500 |
| by_receiver | rtl_6 | six_scene | real_gain | 2000 | 444 | 6454 | -50.0833 |
| by_receiver | rtl_6 | practical_low_urban | real_gain | 2000 | 134 | 869 | -36.7500 |
| by_receiver | rtl_6 | clean | real_gain | 2000 | 24 | 89 | -3.2500 |
| by_receiver | rtl_7 | six_scene | real_gain | 2000 | 449 | 6503 | -50.4500 |
| by_receiver | rtl_7 | practical_low_urban | real_gain | 2000 | 107 | 881 | -38.7000 |
| by_receiver | rtl_7 | clean | real_gain | 2000 | 24 | 89 | -3.2500 |
| by_receiver | rtl_8 | six_scene | real_gain | 2000 | 396 | 6583 | -51.5583 |
| by_receiver | rtl_8 | practical_low_urban | real_gain | 2000 | 102 | 922 | -41.0000 |
| by_receiver | rtl_8 | clean | real_gain | 2000 | 24 | 86 | -3.1000 |
| by_receiver | rtl_9 | six_scene | real_gain | 2000 | 390 | 6559 | -51.4083 |
| by_receiver | rtl_9 | practical_low_urban | real_gain | 2000 | 114 | 937 | -41.1500 |
| by_receiver | rtl_9 | clean | real_gain | 2000 | 20 | 85 | -3.2500 |
| by_transmitter | 31（索引 0） | six_scene | real_gain | 2879 | 1958 | 5467 | -20.3138 |
| by_transmitter | 32（索引 1） | six_scene | real_gain | 2879 | 898 | 8895 | -46.2950 |
| by_transmitter | 32（索引 1） | practical_low_urban | real_gain | 2879 | 259 | 1054 | -27.6138 |
| by_transmitter | 32（索引 1） | clean | real_gain | 2879 | 64 | 495 | -14.9705 |
| by_transmitter | 33（索引 2） | six_scene | real_gain | 2886 | 210 | 11977 | -67.9545 |
| by_transmitter | 33（索引 2） | practical_low_urban | real_gain | 2886 | 53 | 1593 | -53.3611 |
| by_transmitter | 33（索引 2） | clean | real_gain | 2886 | 22 | 96 | -2.5641 |
| by_transmitter | 34（索引 3） | six_scene | real_gain | 2890 | 227 | 10546 | -59.5098 |
| by_transmitter | 34（索引 3） | practical_low_urban | real_gain | 2890 | 55 | 1073 | -35.2249 |
| by_transmitter | 35（索引 4） | six_scene | real_gain | 2878 | 368 | 10877 | -60.8582 |
| by_transmitter | 35（索引 4） | practical_low_urban | real_gain | 2878 | 114 | 1346 | -42.8075 |
| by_transmitter | 36（索引 5） | six_scene | real_gain | 2880 | 350 | 5180 | -27.9514 |
| by_transmitter | 36（索引 5） | practical_low_urban | real_gain | 2880 | 173 | 914 | -25.7292 |
| by_transmitter | 37（索引 6） | six_scene | real_gain | 2882 | 119 | 8654 | -49.3581 |
| by_transmitter | 37（索引 6） | practical_low_urban | real_gain | 2882 | 34 | 1480 | -50.1735 |
| by_transmitter | 38（索引 7） | six_scene | real_gain | 2874 | 1354 | 7564 | -36.0125 |
| by_transmitter | 38（索引 7） | practical_low_urban | real_gain | 2874 | 233 | 1129 | -31.1761 |
| by_transmitter | 38（索引 7） | clean | real_gain | 2874 | 32 | 304 | -9.4642 |
| by_transmitter | 39（索引 8） | six_scene | real_gain | 2866 | 209 | 10323 | -58.8160 |
| by_transmitter | 39（索引 8） | practical_low_urban | real_gain | 2866 | 68 | 1632 | -54.5708 |
| by_transmitter | 40（索引 9） | six_scene | real_gain | 2886 | 110 | 13473 | -77.1714 |
| by_transmitter | 40（索引 9） | practical_low_urban | real_gain | 2886 | 64 | 1798 | -60.0832 |

#### wisig

Historical Main and truth were exposed; prior shared pilot physical IDs are excluded in the subset.

**all_registered**

168,000 个物理包。

| 视图 | 候选 | 对照 | 对照准确率 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| clean | 86.5381% | dura_v1 | 86.6155% | 363 | 493 | -130 | -0.0774 [-0.1125, -0.0435] |
| practical_high | 54.3952% | dura_v1 | 84.3446% | 7965 | 58280 | -50315 | -29.9494 [-30.2000, -29.7054] |
| practical_mid | 47.9560% | dura_v1 | 83.0173% | 7867 | 66770 | -58903 | -35.0613 [-35.3244, -34.7964] |
| practical_low_suburban | 42.1696% | dura_v1 | 81.3196% | 7807 | 73579 | -65772 | -39.1500 [-39.4310, -38.8838] |
| practical_high_urban | 51.9958% | dura_v1 | 83.0494% | 8185 | 60355 | -52170 | -31.0536 [-31.3393, -30.7935] |
| practical_mid_urban | 39.3000% | dura_v1 | 75.7208% | 9642 | 70829 | -61187 | -36.4208 [-36.7001, -36.1417] |
| practical_low_urban | 31.4786% | dura_v1 | 68.8089% | 11282 | 73997 | -62715 | -37.3304 [-37.5846, -37.0417] |
| six_scene | 44.5492% | dura_v1 | 79.3768% | 52748 | 403810 | -351062 | -34.8276 [-35.0062, -34.6478] |

六景均值、低城区和 clean 均达到各自最强对照：否。

| 分组 | ID | 指标 | 对照 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | 1-1 | six_scene | dura_v1 | 24000 | 12284 | 41973 | -20.6174 |
| by_receiver | 1-1 | practical_low_urban | dura_v1 | 24000 | 2070 | 9504 | -30.9750 |
| by_receiver | 14-7 | six_scene | dura_v1 | 24000 | 6236 | 76817 | -49.0146 |
| by_receiver | 14-7 | practical_low_urban | dura_v1 | 24000 | 1663 | 11783 | -42.1667 |
| by_receiver | 2-1 | six_scene | dura_v1 | 24000 | 5304 | 66637 | -42.5924 |
| by_receiver | 2-1 | practical_low_urban | dura_v1 | 24000 | 1543 | 11276 | -40.5542 |
| by_receiver | 20-1 | six_scene | dura_v1 | 24000 | 5287 | 59534 | -37.6715 |
| by_receiver | 20-1 | practical_low_urban | dura_v1 | 24000 | 1312 | 10222 | -37.1250 |
| by_receiver | 7-14 | six_scene | dura_v1 | 24000 | 4563 | 61654 | -39.6465 |
| by_receiver | 7-14 | practical_low_urban | dura_v1 | 24000 | 1456 | 10704 | -38.5333 |
| by_receiver | 7-7 | six_scene | dura_v1 | 24000 | 16100 | 39134 | -15.9958 |
| by_receiver | 7-7 | practical_low_urban | dura_v1 | 24000 | 2490 | 9245 | -28.1458 |
| by_receiver | 8-8 | six_scene | dura_v1 | 24000 | 2974 | 58061 | -38.2549 |
| by_receiver | 8-8 | practical_low_urban | dura_v1 | 24000 | 748 | 11263 | -43.8125 |
| by_transmitter | 14-10（索引 0） | six_scene | dura_v1 | 28000 | 226 | 118657 | -70.4946 |
| by_transmitter | 14-10（索引 0） | practical_low_urban | dura_v1 | 28000 | 46 | 20237 | -72.1107 |
| by_transmitter | 14-7（索引 1） | six_scene | dura_v1 | 28000 | 16069 | 64270 | -28.6911 |
| by_transmitter | 14-7（索引 1） | practical_low_urban | dura_v1 | 28000 | 1983 | 9721 | -27.6357 |
| by_transmitter | 20-15（索引 2） | six_scene | dura_v1 | 28000 | 6851 | 75295 | -40.7405 |
| by_transmitter | 20-15（索引 2） | practical_low_urban | dura_v1 | 28000 | 716 | 15268 | -51.9714 |
| by_transmitter | 20-19（索引 3） | six_scene | dura_v1 | 28000 | 22478 | 59021 | -21.7518 |
| by_transmitter | 20-19（索引 3） | practical_low_urban | dura_v1 | 28000 | 4863 | 9290 | -15.8107 |
| by_transmitter | 6-15（索引 4） | six_scene | dura_v1 | 28000 | 367 | 20545 | -12.0107 |
| by_transmitter | 6-15（索引 4） | practical_low_urban | dura_v1 | 28000 | 222 | 9836 | -34.3357 |
| by_transmitter | 8-20（索引 5） | six_scene | dura_v1 | 28000 | 6757 | 66022 | -35.2768 |
| by_transmitter | 8-20（索引 5） | practical_low_urban | dura_v1 | 28000 | 3452 | 9645 | -22.1179 |

**development_excluded**

154,032 个物理包。

| 视图 | 候选 | 对照 | 对照准确率 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| clean | 86.2490% | dura_v1 | 86.3223% | 340 | 453 | -113 | -0.0734 [-0.1110, -0.0389] |
| practical_high | 54.4335% | dura_v1 | 84.0585% | 7394 | 53026 | -45632 | -29.6250 [-29.8808, -29.3647] |
| practical_mid | 48.0595% | dura_v1 | 82.7400% | 7282 | 60701 | -53419 | -34.6805 [-34.9403, -34.3967] |
| practical_low_suburban | 42.2626% | dura_v1 | 81.0072% | 7279 | 66958 | -59679 | -38.7445 [-39.0225, -38.4679] |
| practical_high_urban | 52.0775% | dura_v1 | 82.7640% | 7605 | 54872 | -47267 | -30.6865 [-30.9475, -30.4170] |
| practical_mid_urban | 39.4613% | dura_v1 | 75.4285% | 8964 | 64365 | -55401 | -35.9672 [-36.2478, -35.6679] |
| practical_low_urban | 31.7077% | dura_v1 | 68.5384% | 10465 | 67196 | -56731 | -36.8307 [-37.1398, -36.5196] |
| six_scene | 44.6670% | dura_v1 | 79.0894% | 48989 | 367118 | -318129 | -34.4224 [-34.6001, -34.2370] |

六景均值、低城区和 clean 均达到各自最强对照：否。

| 分组 | ID | 指标 | 对照 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | 1-1 | six_scene | dura_v1 | 20451 | 11334 | 31732 | -16.6235 |
| by_receiver | 1-1 | practical_low_urban | dura_v1 | 20451 | 1933 | 7407 | -26.7664 |
| by_receiver | 14-7 | six_scene | dura_v1 | 22261 | 5925 | 71041 | -48.7519 |
| by_receiver | 14-7 | practical_low_urban | dura_v1 | 22261 | 1559 | 10882 | -41.8804 |
| by_receiver | 2-1 | six_scene | dura_v1 | 22268 | 4924 | 62069 | -42.7706 |
| by_receiver | 2-1 | practical_low_urban | dura_v1 | 22268 | 1436 | 10490 | -40.6592 |
| by_receiver | 20-1 | six_scene | dura_v1 | 22264 | 4877 | 55137 | -37.6243 |
| by_receiver | 20-1 | practical_low_urban | dura_v1 | 22264 | 1218 | 9473 | -37.0778 |
| by_receiver | 7-14 | six_scene | dura_v1 | 22260 | 4232 | 57222 | -39.6751 |
| by_receiver | 7-14 | practical_low_urban | dura_v1 | 22260 | 1336 | 9938 | -38.6433 |
| by_receiver | 7-7 | six_scene | dura_v1 | 22265 | 14935 | 36395 | -16.0641 |
| by_receiver | 7-7 | practical_low_urban | dura_v1 | 22265 | 2296 | 8614 | -28.3764 |
| by_receiver | 8-8 | six_scene | dura_v1 | 22263 | 2762 | 53522 | -38.0003 |
| by_receiver | 8-8 | practical_low_urban | dura_v1 | 22263 | 687 | 10392 | -43.5925 |
| by_transmitter | 14-10（索引 0） | six_scene | dura_v1 | 24163 | 221 | 103050 | -70.9273 |
| by_transmitter | 14-10（索引 0） | practical_low_urban | dura_v1 | 24163 | 45 | 17366 | -71.6840 |
| by_transmitter | 14-7（索引 1） | six_scene | dura_v1 | 25977 | 14876 | 59406 | -28.5701 |
| by_transmitter | 14-7（索引 1） | practical_low_urban | dura_v1 | 25977 | 1855 | 9027 | -27.6090 |
| by_transmitter | 20-15（索引 2） | six_scene | dura_v1 | 25972 | 6388 | 69782 | -40.6810 |
| by_transmitter | 20-15（索引 2） | practical_low_urban | dura_v1 | 25972 | 660 | 14173 | -52.0291 |
| by_transmitter | 20-19（索引 3） | six_scene | dura_v1 | 25977 | 20874 | 54672 | -21.6846 |
| by_transmitter | 20-19（索引 3） | practical_low_urban | dura_v1 | 25977 | 4499 | 8582 | -15.7178 |
| by_transmitter | 6-15（索引 4） | six_scene | dura_v1 | 25972 | 343 | 19048 | -12.0033 |
| by_transmitter | 6-15（索引 4） | practical_low_urban | dura_v1 | 25972 | 211 | 9138 | -34.3716 |
| by_transmitter | 8-20（索引 5） | six_scene | dura_v1 | 25971 | 6287 | 61160 | -35.2143 |
| by_transmitter | 8-20（索引 5） | practical_low_urban | dura_v1 | 25971 | 3195 | 8910 | -22.0053 |

## 阶段内反馈与末端融合的直接配对

### lora

Historical Full was exposed. The development-excluded subset omits recorded b200_2 positions 0..1199.

#### all_registered

30,000 个物理包。

| 视图 | 候选 | 对照 | 对照准确率 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| clean | 93.2167% | terminal | 91.9033% | 907 | 513 | +394 | +1.3133 [+1.0599, +1.5568] |
| practical_high | 36.4367% | terminal | 36.3633% | 1717 | 1695 | +22 | +0.0733 [-0.2902, +0.4567] |
| practical_mid | 34.0333% | terminal | 34.4900% | 1634 | 1771 | -137 | -0.4567 [-0.8367, -0.0599] |
| practical_low_suburban | 32.6567% | terminal | 32.9633% | 1621 | 1713 | -92 | -0.3067 [-0.6634, +0.0602] |
| practical_high_urban | 34.5400% | terminal | 34.7667% | 1711 | 1779 | -68 | -0.2267 [-0.6200, +0.1534] |
| practical_mid_urban | 28.4933% | terminal | 28.7200% | 1495 | 1563 | -68 | -0.2267 [-0.5734, +0.1600] |
| practical_low_urban | 24.2667% | terminal | 24.8100% | 1290 | 1453 | -163 | -0.5433 [-0.8935, -0.1999] |
| six_scene | 31.7378% | terminal | 32.0189% | 9468 | 9974 | -506 | -0.2811 [-0.4317, -0.1211] |

#### development_excluded

28,800 个物理包。

| 视图 | 候选 | 对照 | 对照准确率 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| clean | 93.0000% | terminal | 91.7812% | 861 | 510 | +351 | +1.2188 [+0.9548, +1.4757] |
| practical_high | 36.5000% | terminal | 36.4062% | 1649 | 1622 | +27 | +0.0938 [-0.2848, +0.4931] |
| practical_mid | 34.1181% | terminal | 34.5521% | 1560 | 1685 | -125 | -0.4340 [-0.7847, -0.0347] |
| practical_low_suburban | 32.7292% | terminal | 33.0069% | 1563 | 1643 | -80 | -0.2778 [-0.6632, +0.1007] |
| practical_high_urban | 34.5729% | terminal | 34.7847% | 1647 | 1708 | -61 | -0.2118 [-0.6216, +0.2049] |
| practical_mid_urban | 28.4826% | terminal | 28.7639% | 1426 | 1507 | -81 | -0.2812 [-0.6493, +0.0972] |
| practical_low_urban | 24.2847% | terminal | 24.8160% | 1228 | 1381 | -153 | -0.5312 [-0.8715, -0.1735] |
| six_scene | 31.7812% | terminal | 32.0550% | 9073 | 9546 | -473 | -0.2737 [-0.4375, -0.1082] |

### wisig

Historical Main and truth were exposed. The development-excluded subset omits recorded shared-pilot cross_rx IDs.

#### all_registered

168,000 个物理包。

| 视图 | 候选 | 对照 | 对照准确率 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| clean | 86.5381% | terminal | 86.4738% | 360 | 252 | +108 | +0.0643 [+0.0369, +0.0953] |
| practical_high | 54.3952% | terminal | 52.2875% | 9666 | 6125 | +3541 | +2.1077 [+1.9583, +2.2476] |
| practical_mid | 47.9560% | terminal | 46.7780% | 8662 | 6683 | +1979 | +1.1780 [+1.0249, +1.3161] |
| practical_low_suburban | 42.1696% | terminal | 41.8440% | 7501 | 6954 | +547 | +0.3256 [+0.1886, +0.4691] |
| practical_high_urban | 51.9958% | terminal | 49.8268% | 9635 | 5991 | +3644 | +2.1690 [+2.0196, +2.3131] |
| practical_mid_urban | 39.3000% | terminal | 38.3554% | 7862 | 6275 | +1587 | +0.9446 [+0.8148, +1.0869] |
| practical_low_urban | 31.4786% | terminal | 31.1917% | 6561 | 6079 | +482 | +0.2869 [+0.1601, +0.4126] |
| six_scene | 44.5492% | terminal | 43.3806% | 49887 | 38107 | +11780 | +1.1687 [+1.0932, +1.2414] |

#### development_excluded

154,032 个物理包。

| 视图 | 候选 | 对照 | 对照准确率 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| clean | 86.2490% | terminal | 86.1769% | 343 | 232 | +111 | +0.0721 [+0.0409, +0.1026] |
| practical_high | 54.4335% | terminal | 52.3891% | 8770 | 5621 | +3149 | +2.0444 [+1.8957, +2.2028] |
| practical_mid | 48.0595% | terminal | 46.9669% | 7833 | 6150 | +1683 | +1.0926 [+0.9446, +1.2517] |
| practical_low_suburban | 42.2626% | terminal | 42.0315% | 6788 | 6432 | +356 | +0.2311 [+0.0902, +0.3759] |
| practical_high_urban | 52.0775% | terminal | 49.9942% | 8728 | 5519 | +3209 | +2.0833 [+1.9269, +2.2378] |
| practical_mid_urban | 39.4613% | terminal | 38.5803% | 7170 | 5813 | +1357 | +0.8810 [+0.7524, +1.0290] |
| practical_low_urban | 31.7077% | terminal | 31.4655% | 6013 | 5640 | +373 | +0.2422 [+0.0973, +0.3701] |
| six_scene | 44.6670% | terminal | 43.5712% | 45302 | 35175 | +10127 | +1.0958 [+1.0220, +1.1771] |

