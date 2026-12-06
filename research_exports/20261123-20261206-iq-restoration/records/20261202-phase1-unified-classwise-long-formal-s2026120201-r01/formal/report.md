# 双数据集正式测试结果

独立评分后的已冻结预测；百分比差及置信区间单位为百分点。
六景均值对六个 practical 场景等权；其改对、改错为六景包-场景次数之和。
配对区间按接收机分层重采样物理包，并在各视图中共享抽样。

分组文件的 LoRa 发射机标签索引 0 至 9 对应实际发射机 31 至 40；WiSig 发射机标签索引 0 至 5 依次对应 TX 14-10、14-7、20-15、20-19、6-15、8-20。TX 与同名接收机是不同分组。

[完整逐场景准确率](overall.csv) · [各对照配对结果](paired.csv) · [逐接收机、发射机和日期结果](groups.csv)

## 方法、训练和成本

两数据集共享首轮 MAP 修正、DURA 信道作用估计与正实增益恢复。LoRa 输入和输出为 8,192 点复数 IQ。WiSig 输入和输出为 256 点双通道 IQ。分别拟合 4,800 步，固定末步。识别器和原默认头位于恢复网络外。

权重从各自合法的冻结 R02、R07、R17、原生实增益父分支初始化。新增训练只更新首轮 MAP 中的先验副本和逐频实增益校正。LoRa 与 WiSig 分别使用 4,096 和 12,000 个合法源 U 包、批量 4 和 16。两侧各用同包两份独立模拟，并使用冻结的 W24 E104 或 Tri-SIG-TIME SSL F0 生成干净源包高置信伪标签。训练目标包含困难包伪标签纠错、已判对及干净包保持、波形损失、双视图配对蒸馏和类别加权 KL。两侧源 U 真实 TX、源 V、目标数据和正式评分均未用于拟合。

历史 Full 和 Main 曾曝光。报告同时列全量以及剔除预登记开发包后的子集。LoRa 可用的 DURA 对照为同合同 R69 适配版。固定 WiSig DURA v1.0 权重的 256 点结构在 LoRa 的 8,192 点合同下缺少原版匹配项。

| 数据集 | 训练秒数 | 峰值 CUDA 分配字节 | 教师前向样本次（拟合＋诊断） | 恢复参数／新增训练参数 | B1 p50／p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa | 1380.03 | 5742387200 | 35586+2816 | 5829804／837411 | 262.086／291.969 ms |
| WiSig | 1153.10 | 631598592 | 124802+2816 | 5829804／837411 | 189.735／201.240 ms |

B1 为冻结恢复和原默认头的一次识别。从 8 次预热后的 20 次 CUDA 同步计时计算，输入预先送入 GPU。

[LoRa 冻结权重](project:/local_artifacts/20261202-phase1-unified-classwise-long-formal-s2026120201-r01/local-score/predictions/source/lora/gain.pt) · [WiSig 冻结权重](project:/local_artifacts/20261202-phase1-unified-classwise-long-formal-s2026120201-r01/local-score/predictions/source/wisig/gain.pt)

源域诊断使用每侧 256 个与训练互斥的固定 U 包。以下是对高置信源伪标签的符合情况，以及相对冻结锚点的改对与改错。正式矩阵只使用末步权重。原 1,200 步版当前仅有开发面板分数，预算变化的全量净效应尚缺同包正式对照。

| 数据集 | 步数 | 干净符合数／接受数 | 受扰符合数／接受数 | 受扰改对 | 受扰改错 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa | 1200 | 233／233 | 108／200 | 6 | 5 |
| LoRa | 2400 | 233／233 | 103／200 | 7 | 11 |
| LoRa | 3600 | 233／233 | 107／200 | 6 | 6 |
| LoRa | 4800 | 233／233 | 104／200 | 4 | 7 |
| WiSig | 1200 | 244／244 | 200／219 | 3 | 3 |
| WiSig | 2400 | 244／244 | 198／219 | 4 | 6 |
| WiSig | 3600 | 244／244 | 199／219 | 5 | 6 |
| WiSig | 4800 | 244／244 | 200／219 | 5 | 5 |

## lora

数据曝光：Historical Full and the explicitly registered development receiver/position ranges were exposed.

范围说明：LoRa original fixed DURA v1 checkpoint under LoRa contract unavailable

### all_registered（30000 个物理包）

| 视图 | direct | r17 | real_gain | lora_r69_adapt | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 95.2200% | 95.1433% | 95.5467% | 95.2200% | 95.5467% |
| practical_high | 90.0633% | 54.6667% | 92.9000% | 90.0800% | 92.6167% |
| practical_mid | 82.7700% | 42.9900% | 89.0100% | 82.8167% | 87.2400% |
| practical_low_suburban | 75.6400% | 37.5767% | 84.8667% | 75.6200% | 82.3467% |
| practical_high_urban | 85.7467% | 52.4233% | 89.7733% | 85.7867% | 89.4733% |
| practical_mid_urban | 63.7733% | 35.5533% | 75.1133% | 63.9400% | 73.9133% |
| practical_low_urban | 47.7167% | 27.6400% | 62.1167% | 47.9167% | 61.0200% |
| six_scene | 74.2850% | 41.8083% | 82.2967% | 74.3600% | 81.1017% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 81.1017% | 82.2967% | -1.1950 | 否 |
| practical_low_urban | 61.0200% | 62.1167% | -1.0967 | 否 |
| clean | 95.5467% | 95.5467% | +0.0000 | 是 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 223 | 125 | +98 | +0.3267 [+0.2100, +0.4433] |
| r17 | clean | 308 | 187 | +121 | +0.4033 [+0.2566, +0.5467] |
| real_gain | clean | 0 | 0 | +0 | +0.0000 [+0.0000, +0.0000] |
| lora_r69_adapt | clean | 223 | 125 | +98 | +0.3267 [+0.2100, +0.4433] |
| direct | practical_high | 1210 | 444 | +766 | +2.5533 [+2.2966, +2.8367] |
| r17 | practical_high | 11934 | 549 | +11385 | +37.9500 [+37.3899, +38.5468] |
| real_gain | practical_high | 168 | 253 | -85 | -0.2833 [-0.4234, -0.1433] |
| lora_r69_adapt | practical_high | 1206 | 445 | +761 | +2.5367 [+2.2732, +2.8234] |
| direct | practical_mid | 2476 | 1135 | +1341 | +4.4700 [+4.0900, +4.8734] |
| r17 | practical_mid | 14182 | 907 | +13275 | +44.2500 [+43.6432, +44.8667] |
| real_gain | practical_mid | 542 | 1073 | -531 | -1.7700 [-2.0235, -1.4966] |
| lora_r69_adapt | practical_mid | 2472 | 1145 | +1327 | +4.4233 [+4.0466, +4.8434] |
| direct | practical_low_suburban | 3714 | 1702 | +2012 | +6.7067 [+6.2467, +7.1768] |
| r17 | practical_low_suburban | 14687 | 1256 | +13431 | +44.7700 [+44.0867, +45.4000] |
| real_gain | practical_low_suburban | 885 | 1641 | -756 | -2.5200 [-2.8433, -2.2133] |
| lora_r69_adapt | practical_low_suburban | 3713 | 1695 | +2018 | +6.7267 [+6.2599, +7.2100] |
| direct | practical_high_urban | 1758 | 640 | +1118 | +3.7267 [+3.4167, +4.0467] |
| r17 | practical_high_urban | 11849 | 734 | +11115 | +37.0500 [+36.4199, +37.6300] |
| real_gain | practical_high_urban | 252 | 342 | -90 | -0.3000 [-0.4434, -0.1499] |
| lora_r69_adapt | practical_high_urban | 1744 | 638 | +1106 | +3.6867 [+3.3700, +4.0068] |
| direct | practical_mid_urban | 4750 | 1708 | +3042 | +10.1400 [+9.6199, +10.6301] |
| r17 | practical_mid_urban | 12874 | 1366 | +11508 | +38.3600 [+37.7065, +39.0068] |
| real_gain | practical_mid_urban | 765 | 1125 | -360 | -1.2000 [-1.4967, -0.9266] |
| lora_r69_adapt | practical_mid_urban | 4715 | 1723 | +2992 | +9.9733 [+9.4500, +10.4334] |
| direct | practical_low_urban | 6289 | 2298 | +3991 | +13.3033 [+12.7232, +13.8734] |
| r17 | practical_low_urban | 12002 | 1988 | +10014 | +33.3800 [+32.7196, +34.1001] |
| real_gain | practical_low_urban | 1081 | 1410 | -329 | -1.0967 [-1.3934, -0.7467] |
| lora_r69_adapt | practical_low_urban | 6240 | 2309 | +3931 | +13.1033 [+12.5164, +13.6734] |
| direct | six_scene | 20197 | 7927 | +12270 | +6.8167 [+6.6266, +7.0028] |
| r17 | six_scene | 77528 | 6800 | +70728 | +39.2933 [+38.9699, +39.6083] |
| real_gain | six_scene | 3693 | 5844 | -2151 | -1.1950 [-1.2978, -1.0728] |
| lora_r69_adapt | six_scene | 20090 | 7955 | +12135 | +6.7417 [+6.5561, +6.9217] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | n210_1 | clean | 2000 | 3 | 25 | -1.1000 |
| by_receiver | r17 | n210_2 | clean | 2000 | 5 | 33 | -1.4000 |
| by_receiver | real_gain | b210_2 | practical_low_suburban | 2000 | 44 | 133 | -4.4500 |
| by_receiver | lora_r69_adapt | n210_1 | clean | 2000 | 3 | 25 | -1.1000 |
| by_transmitter | direct | 7 | clean | 3000 | 18 | 65 | -1.5667 |
| by_transmitter | r17 | 7 | clean | 3000 | 9 | 116 | -3.5667 |
| by_transmitter | real_gain | 0 | practical_low_suburban | 3000 | 59 | 373 | -10.4667 |
| by_transmitter | lora_r69_adapt | 7 | clean | 3000 | 18 | 65 | -1.5667 |
| by_day | direct | date_unavailable | clean | 30000 | 223 | 125 | +0.3267 |
| by_day | r17 | date_unavailable | clean | 30000 | 308 | 187 | +0.4033 |
| by_day | real_gain | date_unavailable | practical_low_suburban | 30000 | 885 | 1641 | -2.5200 |
| by_day | lora_r69_adapt | date_unavailable | clean | 30000 | 223 | 125 | +0.3267 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

### development_excluded（15000 个物理包）

| 视图 | direct | r17 | real_gain | lora_r69_adapt | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 95.3933% | 95.3133% | 95.6800% | 95.3933% | 95.6800% |
| practical_high | 90.3867% | 54.4133% | 92.9867% | 90.3867% | 92.8000% |
| practical_mid | 83.0600% | 43.1200% | 89.2933% | 83.1067% | 87.3333% |
| practical_low_suburban | 75.5933% | 37.2667% | 85.0733% | 75.5467% | 82.6400% |
| practical_high_urban | 85.7600% | 52.3467% | 89.8800% | 85.8600% | 89.6467% |
| practical_mid_urban | 63.8933% | 35.8333% | 75.2533% | 64.1400% | 73.8000% |
| practical_low_urban | 47.2867% | 27.5467% | 62.0733% | 47.4600% | 61.0533% |
| six_scene | 74.3300% | 41.7544% | 82.4267% | 74.4167% | 81.2122% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 81.2122% | 82.4267% | -1.2144 | 否 |
| practical_low_urban | 61.0533% | 62.0733% | -1.0200 | 否 |
| clean | 95.6800% | 95.6800% | +0.0000 | 是 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 104 | 61 | +43 | +0.2867 [+0.1133, +0.4535] |
| r17 | clean | 149 | 94 | +55 | +0.3667 [+0.1600, +0.5733] |
| real_gain | clean | 0 | 0 | +0 | +0.0000 [+0.0000, +0.0000] |
| lora_r69_adapt | clean | 104 | 61 | +43 | +0.2867 [+0.1133, +0.4535] |
| direct | practical_high | 575 | 213 | +362 | +2.4133 [+2.0400, +2.7600] |
| r17 | practical_high | 6012 | 254 | +5758 | +38.3867 [+37.4733, +39.2070] |
| real_gain | practical_high | 88 | 116 | -28 | -0.1867 [-0.3800, +0.0000] |
| lora_r69_adapt | practical_high | 575 | 213 | +362 | +2.4133 [+2.0467, +2.7602] |
| direct | practical_mid | 1224 | 583 | +641 | +4.2733 [+3.7133, +4.8400] |
| r17 | practical_mid | 7075 | 443 | +6632 | +44.2133 [+43.3330, +45.0935] |
| real_gain | practical_mid | 247 | 541 | -294 | -1.9600 [-2.3202, -1.6133] |
| lora_r69_adapt | practical_mid | 1227 | 593 | +634 | +4.2267 [+3.6865, +4.7870] |
| direct | practical_low_suburban | 1872 | 815 | +1057 | +7.0467 [+6.4065, +7.7602] |
| r17 | practical_low_suburban | 7405 | 599 | +6806 | +45.3733 [+44.5198, +46.2868] |
| real_gain | practical_low_suburban | 409 | 774 | -365 | -2.4333 [-2.8935, -1.9733] |
| lora_r69_adapt | practical_low_suburban | 1872 | 808 | +1064 | +7.0933 [+6.4463, +7.8200] |
| direct | practical_high_urban | 893 | 310 | +583 | +3.8867 [+3.4400, +4.3467] |
| r17 | practical_high_urban | 5951 | 356 | +5595 | +37.3000 [+36.4397, +38.1135] |
| real_gain | practical_high_urban | 129 | 164 | -35 | -0.2333 [-0.4602, -0.0200] |
| lora_r69_adapt | practical_high_urban | 885 | 317 | +568 | +3.7867 [+3.3400, +4.2400] |
| direct | practical_mid_urban | 2339 | 853 | +1486 | +9.9067 [+9.2195, +10.5933] |
| r17 | practical_mid_urban | 6420 | 725 | +5695 | +37.9667 [+37.0133, +38.9733] |
| real_gain | practical_mid_urban | 383 | 601 | -218 | -1.4533 [-1.8467, -1.0600] |
| lora_r69_adapt | practical_mid_urban | 2321 | 872 | +1449 | +9.6600 [+8.9732, +10.4068] |
| direct | practical_low_urban | 3216 | 1151 | +2065 | +13.7667 [+12.8797, +14.5737] |
| r17 | practical_low_urban | 6044 | 1018 | +5026 | +33.5067 [+32.4733, +34.4403] |
| real_gain | practical_low_urban | 570 | 723 | -153 | -1.0200 [-1.5068, -0.5530] |
| lora_r69_adapt | practical_low_urban | 3196 | 1157 | +2039 | +13.5933 [+12.7198, +14.4267] |
| direct | six_scene | 10119 | 3925 | +6194 | +6.8822 [+6.6299, +7.1523] |
| r17 | six_scene | 38907 | 3395 | +35512 | +39.4578 [+38.9767, +39.8925] |
| real_gain | six_scene | 1826 | 2919 | -1093 | -1.2144 [-1.3789, -1.0622] |
| lora_r69_adapt | six_scene | 10076 | 3960 | +6116 | +6.7956 [+6.5277, +7.0656] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | n210_1 | clean | 1400 | 2 | 17 | -1.0714 |
| by_receiver | r17 | n210_2 | clean | 1400 | 4 | 26 | -1.5714 |
| by_receiver | real_gain | b210_2 | practical_low_suburban | 1400 | 32 | 90 | -4.1429 |
| by_receiver | lora_r69_adapt | n210_1 | clean | 1400 | 2 | 17 | -1.0714 |
| by_transmitter | direct | 7 | clean | 1469 | 10 | 40 | -2.0422 |
| by_transmitter | r17 | 7 | clean | 1469 | 5 | 64 | -4.0163 |
| by_transmitter | real_gain | 0 | practical_low_suburban | 1468 | 27 | 161 | -9.1281 |
| by_transmitter | lora_r69_adapt | 7 | clean | 1469 | 10 | 40 | -2.0422 |
| by_day | direct | date_unavailable | clean | 15000 | 104 | 61 | +0.2867 |
| by_day | r17 | date_unavailable | clean | 15000 | 149 | 94 | +0.3667 |
| by_day | real_gain | date_unavailable | practical_low_suburban | 15000 | 409 | 774 | -2.4333 |
| by_day | lora_r69_adapt | date_unavailable | clean | 15000 | 104 | 61 | +0.2867 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

## wisig

数据曝光：Historical Main and truth were exposed; prior shared pilot physical IDs are excluded in the subset.

### all_registered（168000 个物理包）

| 视图 | direct | r17 | real_gain | dura_v1 | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 86.5387% | 86.3905% | 85.1988% | 86.6155% | 86.3905% |
| practical_high | 80.6161% | 83.4030% | 79.0804% | 84.3446% | 82.7208% |
| practical_mid | 78.1119% | 81.4048% | 75.9238% | 83.0173% | 81.2036% |
| practical_low_suburban | 75.7440% | 79.5988% | 72.7863% | 81.3196% | 79.4399% |
| practical_high_urban | 77.0548% | 82.0869% | 74.9685% | 83.0494% | 81.5786% |
| practical_mid_urban | 62.8113% | 74.4940% | 58.2768% | 75.7208% | 75.1077% |
| practical_low_urban | 51.5827% | 67.3821% | 45.7012% | 68.8089% | 68.5964% |
| six_scene | 70.9868% | 78.0616% | 67.7895% | 79.3768% | 78.1078% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 78.1078% | 79.3768% | -1.2689 | 否 |
| practical_low_urban | 68.5964% | 68.8089% | -0.2125 | 否 |
| clean | 86.3905% | 86.6155% | -0.2250 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 378 | 627 | -249 | -0.1482 [-0.1851, -0.1119] |
| r17 | clean | 0 | 0 | +0 | +0.0000 [+0.0000, +0.0000] |
| real_gain | clean | 3727 | 1725 | +2002 | +1.1917 [+1.1107, +1.2786] |
| dura_v1 | clean | 438 | 816 | -378 | -0.2250 [-0.2679, -0.1821] |
| direct | practical_high | 11796 | 8260 | +3536 | +2.1048 [+1.9464, +2.2751] |
| r17 | practical_high | 2737 | 3883 | -1146 | -0.6821 [-0.7697, -0.5851] |
| real_gain | practical_high | 13785 | 7669 | +6116 | +3.6405 [+3.4774, +3.8137] |
| dura_v1 | practical_high | 4831 | 7559 | -2728 | -1.6238 [-1.7500, -1.4976] |
| direct | practical_mid | 14729 | 9535 | +5194 | +3.0917 [+2.9220, +3.2911] |
| r17 | practical_mid | 3240 | 3578 | -338 | -0.2012 [-0.2988, -0.1036] |
| real_gain | practical_mid | 17681 | 8811 | +8870 | +5.2798 [+5.0905, +5.4643] |
| dura_v1 | practical_mid | 5848 | 8895 | -3047 | -1.8137 [-1.9542, -1.6768] |
| direct | practical_low_suburban | 17306 | 11097 | +6209 | +3.6958 [+3.4963, +3.8994] |
| r17 | practical_low_suburban | 3359 | 3626 | -267 | -0.1589 [-0.2560, -0.0589] |
| real_gain | practical_low_suburban | 21392 | 10214 | +11178 | +6.6536 [+6.4399, +6.8495] |
| dura_v1 | practical_low_suburban | 7141 | 10299 | -3158 | -1.8798 [-2.0280, -1.7273] |
| direct | practical_high_urban | 16337 | 8737 | +7600 | +4.5238 [+4.3452, +4.7036] |
| r17 | practical_high_urban | 3138 | 3992 | -854 | -0.5083 [-0.5989, -0.4113] |
| real_gain | practical_high_urban | 19108 | 8003 | +11105 | +6.6101 [+6.4167, +6.8000] |
| dura_v1 | practical_high_urban | 5962 | 8433 | -2471 | -1.4708 [-1.6101, -1.3292] |
| direct | practical_mid_urban | 32853 | 12195 | +20658 | +12.2964 [+12.0458, +12.5441] |
| r17 | practical_mid_urban | 5743 | 4712 | +1031 | +0.6137 [+0.4929, +0.7286] |
| real_gain | practical_mid_urban | 38973 | 10697 | +28276 | +16.8310 [+16.5951, +17.0769] |
| dura_v1 | practical_mid_urban | 11268 | 12298 | -1030 | -0.6131 [-0.7935, -0.4374] |
| direct | practical_low_urban | 43089 | 14506 | +28583 | +17.0137 [+16.7475, +17.2917] |
| r17 | practical_low_urban | 7639 | 5599 | +2040 | +1.2143 [+1.0768, +1.3476] |
| real_gain | practical_low_urban | 51276 | 12812 | +38464 | +22.8952 [+22.6291, +23.1661] |
| dura_v1 | practical_low_urban | 15411 | 15768 | -357 | -0.2125 [-0.4096, +0.0072] |
| direct | six_scene | 136110 | 64330 | +71780 | +7.1210 [+7.0001, +7.2386] |
| r17 | six_scene | 25856 | 25390 | +466 | +0.0462 [-0.0019, +0.0949] |
| real_gain | six_scene | 162215 | 58206 | +104009 | +10.3184 [+10.2088, +10.4362] |
| dura_v1 | six_scene | 50461 | 63252 | -12791 | -1.2689 [-1.3563, -1.1884] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | 20-1 | practical_low_suburban | 24000 | 2010 | 2587 | -2.4042 |
| by_receiver | r17 | 14-7 | practical_high | 24000 | 440 | 1595 | -4.8125 |
| by_receiver | real_gain | 20-1 | practical_high | 24000 | 1340 | 1962 | -2.5917 |
| by_receiver | dura_v1 | 14-7 | practical_low_suburban | 24000 | 604 | 3633 | -12.6208 |
| by_transmitter | direct | 1 | practical_low_suburban | 28000 | 2390 | 5527 | -11.2036 |
| by_transmitter | r17 | 3 | practical_low_urban | 28000 | 796 | 3042 | -8.0214 |
| by_transmitter | real_gain | 1 | practical_low_suburban | 28000 | 3200 | 4807 | -5.7393 |
| by_transmitter | dura_v1 | 1 | practical_low_suburban | 28000 | 1609 | 4833 | -11.5143 |
| by_day | direct | 2021_03_08 | clean | 42000 | 70 | 208 | -0.3286 |
| by_day | r17 | 2021_03_08 | practical_high | 42000 | 448 | 1071 | -1.4833 |
| by_day | real_gain | 2021_03_23 | clean | 42000 | 666 | 512 | +0.3667 |
| by_day | dura_v1 | 2021_03_15 | practical_low_suburban | 42000 | 1902 | 3011 | -2.6405 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

### development_excluded（5632 个物理包）

| 视图 | direct | r17 | real_gain | dura_v1 | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 81.0902% | 81.0369% | 79.9361% | 81.1967% | 81.0369% |
| practical_high | 78.9418% | 79.1548% | 76.8821% | 80.7351% | 78.8352% |
| practical_mid | 76.5270% | 77.1484% | 73.8814% | 79.3679% | 77.5923% |
| practical_low_suburban | 73.5973% | 75.1420% | 70.7919% | 77.7166% | 74.7514% |
| practical_high_urban | 74.7337% | 77.8232% | 72.2656% | 79.5632% | 77.5746% |
| practical_mid_urban | 62.2692% | 71.1825% | 57.1555% | 73.5440% | 72.1236% |
| practical_low_urban | 50.1953% | 63.6186% | 44.4425% | 67.2585% | 65.1101% |
| six_scene | 69.3774% | 74.0116% | 65.9032% | 76.3642% | 74.3312% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 74.3312% | 76.3642% | -2.0330 | 否 |
| practical_low_urban | 65.1101% | 67.2585% | -2.1484 | 否 |
| clean | 81.0369% | 81.1967% | -0.1598 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 24 | 27 | -3 | -0.0533 [-0.3018, +0.1776] |
| r17 | clean | 0 | 0 | +0 | +0.0000 [+0.0000, +0.0000] |
| real_gain | clean | 118 | 56 | +62 | +1.1009 [+0.6747, +1.5625] |
| dura_v1 | clean | 21 | 30 | -9 | -0.1598 [-0.3906, +0.0710] |
| direct | practical_high | 345 | 351 | -6 | -0.1065 [-1.0298, +0.7990] |
| r17 | practical_high | 105 | 123 | -18 | -0.3196 [-0.8350, +0.2131] |
| real_gain | practical_high | 419 | 309 | +110 | +1.9531 [+1.0298, +2.7526] |
| dura_v1 | practical_high | 147 | 254 | -107 | -1.8999 [-2.5923, -1.2425] |
| direct | practical_mid | 442 | 382 | +60 | +1.0653 [+0.1230, +2.0419] |
| r17 | practical_mid | 143 | 118 | +25 | +0.4439 [-0.1243, +0.9943] |
| real_gain | practical_mid | 544 | 335 | +209 | +3.7109 [+2.7335, +4.7585] |
| dura_v1 | practical_mid | 193 | 293 | -100 | -1.7756 [-2.5746, -0.9943] |
| direct | practical_low_suburban | 505 | 440 | +65 | +1.1541 [+0.1598, +2.2199] |
| r17 | practical_low_suburban | 119 | 141 | -22 | -0.3906 [-0.9588, +0.1420] |
| real_gain | practical_low_suburban | 626 | 403 | +223 | +3.9595 [+2.8587, +5.1682] |
| dura_v1 | practical_low_suburban | 193 | 360 | -167 | -2.9652 [-3.7997, -2.1484] |
| direct | practical_high_urban | 519 | 359 | +160 | +2.8409 [+1.7933, +3.7646] |
| r17 | practical_high_urban | 117 | 131 | -14 | -0.2486 [-0.8523, +0.3018] |
| real_gain | practical_high_urban | 621 | 322 | +299 | +5.3089 [+4.2427, +6.2500] |
| dura_v1 | practical_high_urban | 181 | 293 | -112 | -1.9886 [-2.7881, -1.2074] |
| direct | practical_mid_urban | 1026 | 471 | +555 | +9.8544 [+8.5227, +11.1510] |
| r17 | practical_mid_urban | 220 | 167 | +53 | +0.9411 [+0.3192, +1.6158] |
| real_gain | practical_mid_urban | 1239 | 396 | +843 | +14.9680 [+13.6359, +16.2464] |
| dura_v1 | practical_mid_urban | 347 | 427 | -80 | -1.4205 [-2.3970, -0.4794] |
| direct | practical_low_urban | 1412 | 572 | +840 | +14.9148 [+13.4761, +16.3534] |
| r17 | practical_low_urban | 279 | 195 | +84 | +1.4915 [+0.7275, +2.3082] |
| real_gain | practical_low_urban | 1636 | 472 | +1164 | +20.6676 [+19.2112, +22.1058] |
| dura_v1 | practical_low_urban | 467 | 588 | -121 | -2.1484 [-3.3026, -1.1004] |
| direct | six_scene | 4249 | 2575 | +1674 | +4.9538 [+4.3234, +5.5695] |
| r17 | six_scene | 983 | 875 | +108 | +0.3196 [+0.0384, +0.5859] |
| real_gain | six_scene | 5085 | 2237 | +2848 | +8.4280 [+7.7651, +9.0732] |
| dura_v1 | six_scene | 1528 | 2215 | -687 | -2.0330 [-2.4683, -1.5891] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | 20-1 | practical_low_suburban | 799 | 40 | 115 | -9.3867 |
| by_receiver | r17 | 14-7 | practical_high | 847 | 14 | 70 | -6.6116 |
| by_receiver | real_gain | 20-1 | practical_high | 799 | 20 | 98 | -9.7622 |
| by_receiver | dura_v1 | 14-7 | practical_low_suburban | 847 | 20 | 159 | -16.4109 |
| by_transmitter | direct | 1 | practical_low_suburban | 984 | 58 | 229 | -17.3780 |
| by_transmitter | r17 | 3 | practical_low_urban | 944 | 37 | 99 | -6.5678 |
| by_transmitter | real_gain | 1 | practical_low_suburban | 984 | 82 | 198 | -11.7886 |
| by_transmitter | dura_v1 | 1 | practical_low_suburban | 984 | 39 | 134 | -9.6545 |
| by_day | direct | 2021_03_08 | practical_high_urban | 10 | 0 | 1 | -10.0000 |
| by_day | r17 | 2021_03_23 | practical_mid | 8 | 0 | 1 | -12.5000 |
| by_day | real_gain | 2021_03_08 | practical_low_suburban | 10 | 0 | 1 | -10.0000 |
| by_day | dura_v1 | 2021_03_08 | practical_high_urban | 10 | 0 | 3 | -30.0000 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

