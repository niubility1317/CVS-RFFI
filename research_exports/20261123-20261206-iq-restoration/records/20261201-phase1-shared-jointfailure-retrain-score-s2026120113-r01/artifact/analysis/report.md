# 双数据集正式测试结果

独立评分后的已冻结预测；百分比差及置信区间单位为百分点。
六景均值对六个 practical 场景等权；其改对、改错为六景包-场景次数之和。
配对区间按接收机分层重采样物理包，并在各视图中共享抽样。

分组文件的 LoRa 发射机标签索引 0 至 9 对应实际发射机 31 至 40；WiSig 发射机标签索引 0 至 5 依次对应 TX 14-10、14-7、20-15、20-19、6-15、8-20。TX 与同名接收机是不同分组。

[完整逐场景准确率](overall.csv) · [各对照配对结果](paired.csv) · [逐接收机、发射机和日期结果](groups.csv)

## 方法、训练和成本

本轮选用困难包联合恢复。两侧共享逐包相位跟踪、逐频实增益、R17 先验和信道作用估计，以及两步共轭梯度求解。LoRa 实增益分支使用原始 8,192 点包幅度，WiSig 使用归一化的 256 点包。每个数据集分别训练权重。

两侧融合模块和优化器均重新初始化。R02／R07／R17 及实增益组件从各自数据契约内的源权重开始微调。LoRa 使用已授权的通用源 U 扰动，WiSig 使用该数据集已授权的源 practical 扰动。融合模块和优化器均独立于上一轮困难包联合恢复的训练产物。

每侧固定 4,096 个源 U 物理位置，种子 2026120113，末步 1,000，LoRa／WiSig 批量 2／16。教师分别是冻结的 LoRa W24 E104 和 WiSig Tri-SIG-TIME SSL F0 默认头。训练使用波形和 clean 保持、教师一致性、置信门槛 0.95 的伪标签交叉熵、困难包权重、配对信道作用约束及锚点间隔。AdamW 初始学习率为融合模块 3e-4，先验、信道估计和实增益 1e-5。真实 U TX、源 V 和目标读取次数均为 0。

| 数据集 | 训练耗时（分钟） | 训练峰值 CUDA 分配（字节） | 教师前向样本次 | 接受伪标签次数 | 恢复路径参数 | 冻结识别器参数 | B1 中位／P95（ms） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRa | 32.08 | 2,136,372,736 | 20,020 | 1,829/2,002 | 9,669,419 | 507,589 | 247.52 / 320.13 |
| WiSig | 22.57 | 578,212,352 | 160,160 | 15,498/16,016 | 9,661,483 | 232,993 | 225.87 / 247.94 |

两侧的新增融合模块均为 14,244 个参数。可训练先验、信道作用估计和实增益模块分别为 2,507,526、851,589 和 11,233 个参数。训练耗时覆盖源配对准备和启动检查。B1 为 RTX 3090 上含恢复和冻结默认头的同步时延，输入张量在计时前已就位，每侧预热 8 次、测量 20 次。测试分片峰值 CUDA 分配为 LoRa 291,313,152 字节和 WiSig 470,666,752 字节。 [参数和延迟记录](../model-resource-readback.json)

LoRa 恢复输入输出为 `[B,8192]` complex64。WiSig 共同核心接收和输出 `[B,256]` complex64，按 DURA 原参考表示为 `[B,2,256]` FP32。每侧采用本轮实际冻结权重和合法源 IQ 核查。 [原生 IQ 核查](../../../20261201-phase1-shared-jointfailure-retrain-formal-s2026120113-r01/artifact/native-iq-io-readback.json)

LoRa 的 DURA 对照使用同合同独立训练的 R69 适配版。WiSig 使用固定的 DURA v1。完整数据包含曾参与历史评测的基准。开发排除子集进一步去除预先登记的 6,000 个 LoRa 位置和 68,368 个 WiSig cross_rx ID。

[LoRa 冻结权重](project:/local_artifacts/20261201-phase1-shared-jointfailure-retrain-s2026120113-r01/frozen/lora) · [WiSig 冻结权重](project:/local_artifacts/20261201-phase1-shared-jointfailure-retrain-s2026120113-r01/frozen/wisig)


## lora

数据曝光：Historical Full and the explicitly registered development receiver/position ranges were exposed.

范围说明：LoRa original fixed DURA v1 checkpoint under LoRa contract unavailable

### all_registered（30000 个物理包）

| 视图 | direct | r17 | real_gain | lora_r69_adapt | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 95.2200% | 95.1433% | 95.5467% | 95.2200% | 95.5200% |
| practical_high | 90.0633% | 54.6667% | 92.9000% | 90.0800% | 89.1667% |
| practical_mid | 82.7700% | 42.9900% | 89.0100% | 82.8167% | 86.1233% |
| practical_low_suburban | 75.6400% | 37.5767% | 84.8667% | 75.6200% | 82.9167% |
| practical_high_urban | 85.7467% | 52.4233% | 89.7733% | 85.7867% | 86.4900% |
| practical_mid_urban | 63.7733% | 35.5533% | 75.1133% | 63.9400% | 73.1500% |
| practical_low_urban | 47.7167% | 27.6400% | 62.1167% | 47.9167% | 61.2833% |
| six_scene | 74.2850% | 41.8083% | 82.2967% | 74.3600% | 79.8550% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 79.8550% | 82.2967% | -2.4417 | 否 |
| practical_low_urban | 61.2833% | 62.1167% | -0.8333 | 否 |
| clean | 95.5200% | 95.5467% | -0.0267 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 216 | 126 | +90 | +0.3000 [+0.1832, +0.4167] |
| r17 | clean | 283 | 170 | +113 | +0.3767 [+0.2333, +0.5133] |
| real_gain | clean | 40 | 48 | -8 | -0.0267 [-0.0833, +0.0300] |
| lora_r69_adapt | clean | 216 | 126 | +90 | +0.3000 [+0.1832, +0.4167] |
| direct | practical_high | 1310 | 1579 | -269 | -0.8967 [-1.2333, -0.5199] |
| r17 | practical_high | 11195 | 845 | +10350 | +34.5000 [+33.9199, +35.1371] |
| real_gain | practical_high | 481 | 1601 | -1120 | -3.7333 [-4.0300, -3.4233] |
| lora_r69_adapt | practical_high | 1305 | 1579 | -274 | -0.9133 [-1.2534, -0.5366] |
| direct | practical_mid | 2532 | 1526 | +1006 | +3.3533 [+2.9432, +3.7601] |
| r17 | practical_mid | 13952 | 1012 | +12940 | +43.1333 [+42.5000, +43.7601] |
| real_gain | practical_mid | 610 | 1476 | -866 | -2.8867 [-3.1867, -2.5967] |
| lora_r69_adapt | practical_mid | 2524 | 1532 | +992 | +3.3067 [+2.8999, +3.7001] |
| direct | practical_low_suburban | 3791 | 1608 | +2183 | +7.2767 [+6.7999, +7.7367] |
| r17 | practical_low_suburban | 14850 | 1248 | +13602 | +45.3400 [+44.6797, +46.0167] |
| real_gain | practical_low_suburban | 677 | 1262 | -585 | -1.9500 [-2.2401, -1.6767] |
| lora_r69_adapt | practical_low_suburban | 3783 | 1594 | +2189 | +7.2967 [+6.8133, +7.7437] |
| direct | practical_high_urban | 1835 | 1612 | +223 | +0.7433 [+0.3533, +1.1334] |
| r17 | practical_high_urban | 11189 | 969 | +10220 | +34.0667 [+33.4166, +34.6802] |
| real_gain | practical_high_urban | 504 | 1489 | -985 | -3.2833 [-3.5533, -3.0033] |
| lora_r69_adapt | practical_high_urban | 1825 | 1614 | +211 | +0.7033 [+0.3232, +1.1000] |
| direct | practical_mid_urban | 4810 | 1997 | +2813 | +9.3767 [+8.8598, +9.8734] |
| r17 | practical_mid_urban | 12771 | 1492 | +11279 | +37.5967 [+36.9498, +38.2568] |
| real_gain | practical_mid_urban | 569 | 1158 | -589 | -1.9633 [-2.2200, -1.6833] |
| lora_r69_adapt | practical_mid_urban | 4769 | 2006 | +2763 | +9.2100 [+8.6966, +9.7000] |
| direct | practical_low_urban | 6355 | 2285 | +4070 | +13.5667 [+12.9465, +14.1167] |
| r17 | practical_low_urban | 12057 | 1964 | +10093 | +33.6433 [+32.9965, +34.2602] |
| real_gain | practical_low_urban | 609 | 859 | -250 | -0.8333 [-1.0735, -0.5700] |
| lora_r69_adapt | practical_low_urban | 6307 | 2297 | +4010 | +13.3667 [+12.7299, +13.9067] |
| direct | six_scene | 20633 | 10607 | +10026 | +5.5700 [+5.3655, +5.7600] |
| r17 | six_scene | 76014 | 7530 | +68484 | +38.0467 [+37.7095, +38.3567] |
| real_gain | six_scene | 3450 | 7845 | -4395 | -2.4417 [-2.5556, -2.3277] |
| lora_r69_adapt | six_scene | 20513 | 10622 | +9891 | +5.4950 [+5.3006, +5.6817] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | b200_2 | practical_high | 2000 | 63 | 119 | -2.8000 |
| by_receiver | r17 | n210_2 | clean | 2000 | 3 | 31 | -1.4000 |
| by_receiver | real_gain | b200_2 | practical_high | 2000 | 8 | 133 | -6.2500 |
| by_receiver | lora_r69_adapt | b200_2 | practical_high | 2000 | 61 | 118 | -2.8500 |
| by_transmitter | direct | 3 | practical_high_urban | 3000 | 104 | 316 | -7.0667 |
| by_transmitter | r17 | 7 | clean | 3000 | 9 | 100 | -3.0333 |
| by_transmitter | real_gain | 4 | practical_high | 3000 | 25 | 378 | -11.7667 |
| by_transmitter | lora_r69_adapt | 3 | practical_high_urban | 3000 | 103 | 314 | -7.0333 |
| by_day | direct | date_unavailable | practical_high | 30000 | 1310 | 1579 | -0.8967 |
| by_day | r17 | date_unavailable | clean | 30000 | 283 | 170 | +0.3767 |
| by_day | real_gain | date_unavailable | practical_high | 30000 | 481 | 1601 | -3.7333 |
| by_day | lora_r69_adapt | date_unavailable | practical_high | 30000 | 1305 | 1579 | -0.9133 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

### development_excluded（24000 个物理包）

| 视图 | direct | r17 | real_gain | lora_r69_adapt | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 94.6833% | 94.6292% | 95.1125% | 94.6833% | 95.0792% |
| practical_high | 89.7667% | 54.9083% | 92.4833% | 89.7750% | 88.9958% |
| practical_mid | 82.8500% | 43.3708% | 88.8583% | 82.8958% | 86.1333% |
| practical_low_suburban | 75.7958% | 37.8500% | 84.9208% | 75.7750% | 83.0375% |
| practical_high_urban | 85.4875% | 52.7167% | 89.4000% | 85.5333% | 86.3375% |
| practical_mid_urban | 63.9167% | 35.7375% | 75.2625% | 64.0375% | 73.3833% |
| practical_low_urban | 47.8167% | 27.9667% | 62.3792% | 48.0375% | 61.6750% |
| six_scene | 74.2722% | 42.0917% | 82.2174% | 74.3424% | 79.9271% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 79.9271% | 82.2174% | -2.2903 | 否 |
| practical_low_urban | 61.6750% | 62.3792% | -0.7042 | 否 |
| clean | 95.0792% | 95.1125% | -0.0333 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 203 | 108 | +95 | +0.3958 [+0.2458, +0.5333] |
| r17 | clean | 258 | 150 | +108 | +0.4500 [+0.2917, +0.6168] |
| real_gain | clean | 35 | 43 | -8 | -0.0333 [-0.1042, +0.0375] |
| lora_r69_adapt | clean | 203 | 108 | +95 | +0.3958 [+0.2458, +0.5333] |
| direct | practical_high | 1063 | 1248 | -185 | -0.7708 [-1.1418, -0.3583] |
| r17 | practical_high | 8854 | 673 | +8181 | +34.0875 [+33.4248, +34.7921] |
| real_gain | practical_high | 420 | 1257 | -837 | -3.4875 [-3.8000, -3.1747] |
| lora_r69_adapt | practical_high | 1061 | 1248 | -187 | -0.7792 [-1.1502, -0.3706] |
| direct | practical_mid | 2008 | 1220 | +788 | +3.2833 [+2.8124, +3.7543] |
| r17 | practical_mid | 11057 | 794 | +10263 | +42.7625 [+42.0708, +43.4584] |
| real_gain | practical_mid | 496 | 1150 | -654 | -2.7250 [-3.0709, -2.4041] |
| lora_r69_adapt | practical_mid | 2006 | 1229 | +777 | +3.2375 [+2.7625, +3.7168] |
| direct | practical_low_suburban | 3020 | 1282 | +1738 | +7.2417 [+6.7083, +7.7626] |
| r17 | practical_low_suburban | 11821 | 976 | +10845 | +45.1875 [+44.4789, +45.9006] |
| real_gain | practical_low_suburban | 536 | 988 | -452 | -1.8833 [-2.1876, -1.5748] |
| lora_r69_adapt | practical_low_suburban | 3015 | 1272 | +1743 | +7.2625 [+6.7291, +7.7918] |
| direct | practical_high_urban | 1490 | 1286 | +204 | +0.8500 [+0.4166, +1.2501] |
| r17 | practical_high_urban | 8851 | 782 | +8069 | +33.6208 [+32.9166, +34.3127] |
| real_gain | practical_high_urban | 433 | 1168 | -735 | -3.0625 [-3.3792, -2.7499] |
| lora_r69_adapt | practical_high_urban | 1480 | 1287 | +193 | +0.8042 [+0.3623, +1.2169] |
| direct | practical_mid_urban | 3839 | 1567 | +2272 | +9.4667 [+8.9123, +10.0712] |
| r17 | practical_mid_urban | 10222 | 1187 | +9035 | +37.6458 [+36.8875, +38.3254] |
| real_gain | practical_mid_urban | 476 | 927 | -451 | -1.8792 [-2.1708, -1.6000] |
| lora_r69_adapt | practical_mid_urban | 3817 | 1574 | +2243 | +9.3458 [+8.7832, +9.9209] |
| direct | practical_low_urban | 5140 | 1814 | +3326 | +13.8583 [+13.1791, +14.5295] |
| r17 | practical_low_urban | 9667 | 1577 | +8090 | +33.7083 [+32.9874, +34.4125] |
| real_gain | practical_low_urban | 491 | 660 | -169 | -0.7042 [-0.9793, -0.4332] |
| lora_r69_adapt | practical_low_urban | 5107 | 1834 | +3273 | +13.6375 [+13.0040, +14.2837] |
| direct | six_scene | 16560 | 8417 | +8143 | +5.6549 [+5.4263, +5.8778] |
| r17 | six_scene | 60472 | 5989 | +54483 | +37.8354 [+37.4902, +38.1646] |
| real_gain | six_scene | 2852 | 6150 | -3298 | -2.2903 [-2.4188, -2.1541] |
| lora_r69_adapt | six_scene | 16486 | 8444 | +8042 | +5.5847 [+5.3597, +5.8014] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | b200_mini_2 | practical_high_urban | 1400 | 62 | 105 | -3.0714 |
| by_receiver | r17 | n210_2 | clean | 1400 | 2 | 23 | -1.5000 |
| by_receiver | real_gain | b200_2 | practical_high | 200 | 1 | 16 | -7.5000 |
| by_receiver | lora_r69_adapt | b200_2 | practical_high | 200 | 7 | 13 | -3.0000 |
| by_transmitter | direct | 3 | practical_high_urban | 2379 | 90 | 243 | -6.4313 |
| by_transmitter | r17 | 7 | clean | 2392 | 7 | 85 | -3.2609 |
| by_transmitter | real_gain | 4 | practical_high | 2391 | 22 | 305 | -11.8361 |
| by_transmitter | lora_r69_adapt | 3 | practical_high_urban | 2379 | 89 | 243 | -6.4733 |
| by_day | direct | date_unavailable | practical_high | 24000 | 1063 | 1248 | -0.7708 |
| by_day | r17 | date_unavailable | clean | 24000 | 258 | 150 | +0.4500 |
| by_day | real_gain | date_unavailable | practical_high | 24000 | 420 | 1257 | -3.4875 |
| by_day | lora_r69_adapt | date_unavailable | practical_high | 24000 | 1061 | 1248 | -0.7792 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

## wisig

数据曝光：Historical Main and truth were exposed; prior shared pilot physical IDs are excluded in the subset.

### all_registered（168000 个物理包）

| 视图 | direct | r17 | real_gain | dura_v1 | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 86.5387% | 86.3905% | 85.1988% | 86.6155% | 85.9274% |
| practical_high | 80.6161% | 83.4030% | 79.0804% | 84.3446% | 83.0726% |
| practical_mid | 78.1119% | 81.4048% | 75.9238% | 83.0173% | 81.5060% |
| practical_low_suburban | 75.7440% | 79.5988% | 72.7863% | 81.3196% | 80.0113% |
| practical_high_urban | 77.0548% | 82.0869% | 74.9685% | 83.0494% | 81.8655% |
| practical_mid_urban | 62.8113% | 74.4940% | 58.2768% | 75.7208% | 74.9089% |
| practical_low_urban | 51.5827% | 67.3821% | 45.7012% | 68.8089% | 68.1833% |
| six_scene | 70.9868% | 78.0616% | 67.7895% | 79.3768% | 78.2579% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 78.2579% | 79.3768% | -1.1188 | 否 |
| practical_low_urban | 68.1833% | 68.8089% | -0.6256 | 否 |
| clean | 85.9274% | 86.6155% | -0.6881 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 757 | 1784 | -1027 | -0.6113 [-0.6679, -0.5524] |
| r17 | clean | 640 | 1418 | -778 | -0.4631 [-0.5143, -0.4107] |
| real_gain | clean | 3553 | 2329 | +1224 | +0.7286 [+0.6423, +0.8179] |
| dura_v1 | clean | 735 | 1891 | -1156 | -0.6881 [-0.7452, -0.6304] |
| direct | practical_high | 12894 | 8767 | +4127 | +2.4565 [+2.2987, +2.6226] |
| r17 | practical_high | 1966 | 2521 | -555 | -0.3304 [-0.4066, -0.2553] |
| real_gain | practical_high | 15009 | 8302 | +6707 | +3.9923 [+3.8321, +4.1565] |
| dura_v1 | practical_high | 4289 | 6426 | -2137 | -1.2720 [-1.3935, -1.1601] |
| direct | practical_mid | 15412 | 9710 | +5702 | +3.3940 [+3.2166, +3.5852] |
| r17 | practical_mid | 2610 | 2440 | +170 | +0.1012 [+0.0214, +0.1792] |
| real_gain | practical_mid | 18497 | 9119 | +9378 | +5.5821 [+5.3952, +5.7625] |
| dura_v1 | practical_mid | 5524 | 8063 | -2539 | -1.5113 [-1.6417, -1.3815] |
| direct | practical_low_suburban | 17819 | 10650 | +7169 | +4.2673 [+4.0637, +4.4728] |
| r17 | practical_low_suburban | 3205 | 2512 | +693 | +0.4125 [+0.3298, +0.5036] |
| real_gain | practical_low_suburban | 22051 | 9913 | +12138 | +7.2250 [+7.0161, +7.4351] |
| dura_v1 | practical_low_suburban | 6963 | 9161 | -2198 | -1.3083 [-1.4548, -1.1629] |
| direct | practical_high_urban | 17375 | 9293 | +8082 | +4.8107 [+4.6231, +4.9888] |
| r17 | practical_high_urban | 2592 | 2964 | -372 | -0.2214 [-0.3065, -0.1333] |
| real_gain | practical_high_urban | 20234 | 8647 | +11587 | +6.8970 [+6.7107, +7.1006] |
| dura_v1 | practical_high_urban | 5456 | 7445 | -1989 | -1.1839 [-1.3101, -1.0499] |
| direct | practical_mid_urban | 32990 | 12666 | +20324 | +12.0976 [+11.8536, +12.3357] |
| r17 | practical_mid_urban | 5413 | 4716 | +697 | +0.4149 [+0.2988, +0.5292] |
| real_gain | practical_mid_urban | 39033 | 11091 | +27942 | +16.6321 [+16.3904, +16.8792] |
| dura_v1 | practical_mid_urban | 10707 | 12071 | -1364 | -0.8119 [-1.0000, -0.6476] |
| direct | practical_low_urban | 42861 | 14972 | +27889 | +16.6006 [+16.3440, +16.8703] |
| r17 | practical_low_urban | 7392 | 6046 | +1346 | +0.8012 [+0.6643, +0.9381] |
| real_gain | practical_low_urban | 50981 | 13211 | +37770 | +22.4821 [+22.2214, +22.7650] |
| dura_v1 | practical_low_urban | 14521 | 15572 | -1051 | -0.6256 [-0.8107, -0.4256] |
| direct | six_scene | 139351 | 66058 | +73293 | +7.2711 [+7.1572, +7.3891] |
| r17 | six_scene | 23178 | 21199 | +1979 | +0.1963 [+0.1515, +0.2389] |
| real_gain | six_scene | 165805 | 60283 | +105522 | +10.4685 [+10.3549, +10.5884] |
| dura_v1 | six_scene | 47460 | 58738 | -11278 | -1.1188 [-1.2005, -1.0450] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | 20-1 | practical_high | 24000 | 1099 | 2420 | -5.5042 |
| by_receiver | r17 | 14-7 | practical_high | 24000 | 315 | 717 | -1.6750 |
| by_receiver | real_gain | 20-1 | practical_high | 24000 | 1202 | 2599 | -5.8208 |
| by_receiver | dura_v1 | 14-7 | practical_low_suburban | 24000 | 603 | 2865 | -9.4250 |
| by_transmitter | direct | 1 | practical_low_suburban | 28000 | 2640 | 5613 | -10.6179 |
| by_transmitter | r17 | 3 | practical_low_urban | 28000 | 904 | 2801 | -6.7750 |
| by_transmitter | real_gain | 1 | practical_low_suburban | 28000 | 3499 | 4942 | -5.1536 |
| by_transmitter | dura_v1 | 1 | practical_low_suburban | 28000 | 1549 | 4609 | -10.9286 |
| by_day | direct | 2021_03_08 | clean | 42000 | 146 | 604 | -1.0905 |
| by_day | r17 | 2021_03_08 | clean | 42000 | 140 | 460 | -0.7619 |
| by_day | real_gain | 2021_03_23 | clean | 42000 | 586 | 669 | -0.1976 |
| by_day | dura_v1 | 2021_03_01 | practical_mid | 42000 | 1205 | 2012 | -1.9214 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

### development_excluded（99632 个物理包）

| 视图 | direct | r17 | real_gain | dura_v1 | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 85.3441% | 85.2015% | 84.0292% | 85.4394% | 84.8753% |
| practical_high | 80.0245% | 82.3159% | 78.4226% | 83.5073% | 81.9857% |
| practical_mid | 77.5484% | 80.3858% | 75.3142% | 82.1955% | 80.5655% |
| practical_low_suburban | 75.2088% | 78.6344% | 72.1395% | 80.5655% | 79.1091% |
| practical_high_urban | 76.5226% | 81.0452% | 74.3516% | 82.1925% | 80.8335% |
| practical_mid_urban | 62.3856% | 73.5266% | 57.7756% | 75.0211% | 74.0294% |
| practical_low_urban | 51.2918% | 66.6553% | 45.3429% | 68.3847% | 67.6158% |
| six_scene | 70.4969% | 77.0939% | 67.2244% | 78.6444% | 77.3565% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 77.3565% | 78.6444% | -1.2879 | 否 |
| practical_low_urban | 67.6158% | 68.3847% | -0.7688 | 否 |
| clean | 84.8753% | 85.4394% | -0.5641 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 516 | 983 | -467 | -0.4687 [-0.5460, -0.3944] |
| r17 | clean | 434 | 759 | -325 | -0.3262 [-0.3945, -0.2610] |
| real_gain | clean | 2183 | 1340 | +843 | +0.8461 [+0.7246, +0.9565] |
| dura_v1 | clean | 498 | 1060 | -562 | -0.5641 [-0.6434, -0.4878] |
| direct | practical_high | 7462 | 5508 | +1954 | +1.9612 [+1.7303, +2.1842] |
| r17 | practical_high | 1177 | 1506 | -329 | -0.3302 [-0.4346, -0.2258] |
| real_gain | practical_high | 8732 | 5182 | +3550 | +3.5631 [+3.3192, +3.7980] |
| dura_v1 | practical_high | 2430 | 3946 | -1516 | -1.5216 [-1.6762, -1.3670] |
| direct | practical_mid | 8992 | 5986 | +3006 | +3.0171 [+2.7802, +3.2500] |
| r17 | practical_mid | 1625 | 1446 | +179 | +0.1797 [+0.0682, +0.2841] |
| real_gain | practical_mid | 10814 | 5582 | +5232 | +5.2513 [+4.9863, +5.4965] |
| dura_v1 | practical_mid | 3259 | 4883 | -1624 | -1.6300 [-1.7937, -1.4624] |
| direct | practical_low_suburban | 10460 | 6574 | +3886 | +3.9004 [+3.6634, +4.1714] |
| r17 | practical_low_suburban | 1945 | 1472 | +473 | +0.4747 [+0.3633, +0.5912] |
| real_gain | practical_low_suburban | 12937 | 5993 | +6944 | +6.9696 [+6.7056, +7.2427] |
| dura_v1 | practical_low_suburban | 4057 | 5508 | -1451 | -1.4564 [-1.6371, -1.2565] |
| direct | practical_high_urban | 10082 | 5787 | +4295 | +4.3109 [+4.0770, +4.5548] |
| r17 | practical_high_urban | 1574 | 1785 | -211 | -0.2118 [-0.3302, -0.1053] |
| real_gain | practical_high_urban | 11771 | 5313 | +6458 | +6.4819 [+6.2359, +6.7309] |
| dura_v1 | practical_high_urban | 3111 | 4465 | -1354 | -1.3590 [-1.5186, -1.1883] |
| direct | practical_mid_urban | 19465 | 7864 | +11601 | +11.6438 [+11.3094, +11.9732] |
| r17 | practical_mid_urban | 3306 | 2805 | +501 | +0.5029 [+0.3381, +0.6495] |
| real_gain | practical_mid_urban | 22999 | 6805 | +16194 | +16.2538 [+15.9285, +16.5750] |
| dura_v1 | practical_mid_urban | 6291 | 7279 | -988 | -0.9916 [-1.2296, -0.7618] |
| direct | practical_low_urban | 25371 | 9107 | +16264 | +16.3241 [+15.9617, +16.6724] |
| r17 | practical_low_urban | 4525 | 3568 | +957 | +0.9605 [+0.7718, +1.1322] |
| real_gain | practical_low_urban | 30178 | 7987 | +22191 | +22.2730 [+21.9186, +22.6233] |
| dura_v1 | practical_low_urban | 8584 | 9350 | -766 | -0.7688 [-1.0319, -0.5188] |
| direct | six_scene | 81832 | 40826 | +41006 | +6.8596 [+6.6894, +7.0291] |
| r17 | six_scene | 14152 | 12582 | +1570 | +0.2626 [+0.2029, +0.3190] |
| real_gain | six_scene | 97431 | 36862 | +60569 | +10.1321 [+9.9732, +10.3066] |
| dura_v1 | six_scene | 27732 | 35431 | -7699 | -1.2879 [-1.3808, -1.1845] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | 20-1 | practical_high | 14363 | 589 | 1641 | -7.3244 |
| by_receiver | r17 | 14-7 | practical_high | 14673 | 188 | 454 | -1.8129 |
| by_receiver | real_gain | 20-1 | practical_high | 14363 | 636 | 1794 | -8.0624 |
| by_receiver | dura_v1 | 14-7 | practical_mid | 14673 | 279 | 1684 | -9.5754 |
| by_transmitter | direct | 1 | practical_low_suburban | 16820 | 1564 | 3539 | -11.7420 |
| by_transmitter | r17 | 3 | practical_low_urban | 16804 | 599 | 1661 | -6.3199 |
| by_transmitter | real_gain | 1 | practical_low_suburban | 16820 | 2063 | 3057 | -5.9096 |
| by_transmitter | dura_v1 | 1 | practical_low_suburban | 16820 | 877 | 2685 | -10.7491 |
| by_day | direct | 2021_03_08 | clean | 19092 | 64 | 288 | -1.1733 |
| by_day | r17 | 2021_03_08 | clean | 19092 | 66 | 207 | -0.7385 |
| by_day | real_gain | 2021_03_23 | clean | 19450 | 278 | 309 | -0.1594 |
| by_day | dura_v1 | 2021_03_08 | practical_mid | 19092 | 572 | 973 | -2.1004 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

