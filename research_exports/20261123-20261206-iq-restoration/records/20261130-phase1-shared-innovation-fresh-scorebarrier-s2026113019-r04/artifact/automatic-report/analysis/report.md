# 双数据集正式测试结果

独立评分后的已冻结预测；百分比差及置信区间单位为百分点。
六景均值对六个 practical 场景等权；其改对、改错为六景包-场景次数之和。
配对区间按接收机分层重采样物理包，并在各视图中共享抽样。

分组文件的 LoRa 发射机标签索引 0 至 9 对应实际发射机 31 至 40；WiSig 发射机标签索引 0 至 5 依次对应 TX 14-10、14-7、20-15、20-19、6-15、8-20。TX 与同名接收机是不同分组。

[完整逐场景准确率](overall.csv) · [各对照配对结果](paired.csv) · [逐接收机、发射机和日期结果](groups.csv)

## 方法、训练和成本

两数据集共享粗恢复、信道作用估计、三个展开先验、相位对齐逐频实增益与逐包松弛 MAP 求解；LoRa 为 8192 点，WiSig 为 256 点，分别从随机初始化训练全部恢复参数。

逐频实增益作用于相位对齐的接收与物理解之间的差值。

合法源 U 通用扰动／clean 同包训练；冻结识别器与各数据集原恢复教师共同指导，教师只在训练时使用。clean 识别器置信度至少 0.95 时生成伪标签；分类间隔约束仅用于恢复教师与伪标签一致的包。损失包含 clean 与恢复教师识别 KL、伪标签交叉熵、波形教师拟合、分类间隔及 clean 保持。未使用 U 真 TX、源 V 或目标信息训练或选择权重。

| 数据集 | 识别教师 | 恢复教师 | 步数 | Batch | 训练秒数 | 峰值 CUDA 字节 | 恢复参数 | 伪标签接受 / 曝光 | 间隔接受 / 曝光 | B1 时延 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| lora | LoRa W24 E104 | LoRa native real gain | 10000 | 2 | 9476.04 | 2204830208 | 4676467 | 18371 / 20000 | 11315 / 20000 | 127.517 ms |
| wisig | WiSig Tri-SIG-TIME SSL F0 default head | WiSig source-selected R17 | 10000 | 16 | 8730.09 | 648487424 | 4676467 | 146531 / 160000 | 84100 / 160000 | 112.490 ms |

权重：LoRa `runs/20261130-phase1-shared-innovation-fresh-train-s2026113019-r01/lora/model.pt`；WiSig `runs/20261130-phase1-shared-innovation-fresh-train-s2026113019-r01/wisig/model.pt`。训练耗时不含两类教师的历史训练成本。

教师来源、已有标签和伪标签知识及可核实的历史预算见 `docs/goals/SHARED_FUSION_TEACHER_LINEAGE_20261130.md`；未核全的上游耗时保持未知。

目标历史 Full、此前筛查和正式成绩在定义本候选前已曝光；完整样本和排除本任务部分开发包另列，均须结合该曝光背景解读。时延为共享 GPU 上同步批量 1 恢复加默认头，含输入转换及输出回传，不含 checkpoint 载入与信道生成。


## lora

数据曝光：Historical Full and this task's b200_2 positions 0..1199 were exposed.

范围说明：LoRa original fixed DURA v1 checkpoint under LoRa contract unavailable

### all_registered（30000 个物理包）

| 视图 | direct | r17 | real_gain | lora_r69_adapt | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 95.2200% | 95.1433% | 95.5467% | 95.2200% | 95.0000% |
| practical_high | 90.0633% | 54.6667% | 92.9000% | 90.0800% | 90.1767% |
| practical_mid | 82.7700% | 42.9900% | 89.0100% | 82.8167% | 83.7800% |
| practical_low_suburban | 75.6400% | 37.5767% | 84.8667% | 75.6200% | 77.5100% |
| practical_high_urban | 85.7467% | 52.4233% | 89.7733% | 85.7867% | 86.2800% |
| practical_mid_urban | 63.7733% | 35.5533% | 75.1133% | 63.9400% | 65.6533% |
| practical_low_urban | 47.7167% | 27.6400% | 62.1167% | 47.9167% | 50.0167% |
| six_scene | 74.2850% | 41.8083% | 82.2967% | 74.3600% | 75.5694% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 75.5694% | 82.2967% | -6.7272 | 否 |
| practical_low_urban | 50.0167% | 62.1167% | -12.1000 | 否 |
| clean | 95.0000% | 95.5467% | -0.5467 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 299 | 365 | -66 | -0.2200 [-0.3833, -0.0500] |
| r17 | clean | 336 | 379 | -43 | -0.1433 [-0.3034, +0.0302] |
| real_gain | clean | 241 | 405 | -164 | -0.5467 [-0.7034, -0.3799] |
| lora_r69_adapt | clean | 299 | 365 | -66 | -0.2200 [-0.3833, -0.0500] |
| direct | practical_high | 879 | 845 | +34 | +0.1133 [-0.1601, +0.3867] |
| r17 | practical_high | 11521 | 868 | +10653 | +35.5100 [+34.8867, +36.1101] |
| real_gain | practical_high | 570 | 1387 | -817 | -2.7233 [-3.0034, -2.4499] |
| lora_r69_adapt | practical_high | 877 | 848 | +29 | +0.0967 [-0.1800, +0.3667] |
| direct | practical_mid | 1320 | 1017 | +303 | +1.0100 [+0.7099, +1.3200] |
| r17 | practical_mid | 13518 | 1281 | +12237 | +40.7900 [+40.1298, +41.4170] |
| real_gain | practical_mid | 861 | 2430 | -1569 | -5.2300 [-5.6133, -4.8667] |
| lora_r69_adapt | practical_mid | 1320 | 1031 | +289 | +0.9633 [+0.6532, +1.2733] |
| direct | practical_low_suburban | 1724 | 1163 | +561 | +1.8700 [+1.5128, +2.1972] |
| r17 | practical_low_suburban | 13698 | 1718 | +11980 | +39.9333 [+39.2398, +40.5907] |
| real_gain | practical_low_suburban | 1226 | 3433 | -2207 | -7.3567 [-7.8100, -6.9565] |
| lora_r69_adapt | practical_low_suburban | 1736 | 1169 | +567 | +1.8900 [+1.5132, +2.2400] |
| direct | practical_high_urban | 1064 | 904 | +160 | +0.5333 [+0.2433, +0.8172] |
| r17 | practical_high_urban | 11236 | 1079 | +10157 | +33.8567 [+33.2032, +34.4769] |
| real_gain | practical_high_urban | 751 | 1799 | -1048 | -3.4933 [-3.8302, -3.1733] |
| lora_r69_adapt | practical_high_urban | 1082 | 934 | +148 | +0.4933 [+0.1998, +0.7867] |
| direct | practical_mid_urban | 2007 | 1443 | +564 | +1.8800 [+1.4966, +2.2501] |
| r17 | practical_mid_urban | 11176 | 2146 | +9030 | +30.1000 [+29.4366, +30.8067] |
| real_gain | practical_mid_urban | 1673 | 4511 | -2838 | -9.4600 [-9.9767, -8.9499] |
| lora_r69_adapt | practical_mid_urban | 2108 | 1594 | +514 | +1.7133 [+1.3232, +2.1033] |
| direct | practical_low_urban | 2414 | 1724 | +690 | +2.3000 [+1.8766, +2.6900] |
| r17 | practical_low_urban | 9505 | 2792 | +6713 | +22.3767 [+21.6799, +23.0838] |
| real_gain | practical_low_urban | 2274 | 5904 | -3630 | -12.1000 [-12.6534, -11.4764] |
| lora_r69_adapt | practical_low_urban | 2547 | 1917 | +630 | +2.1000 [+1.6532, +2.5135] |
| direct | six_scene | 9408 | 7096 | +2312 | +1.2844 [+1.1344, +1.4328] |
| r17 | six_scene | 70654 | 9884 | +60770 | +33.7611 [+33.4061, +34.1078] |
| real_gain | six_scene | 7355 | 19464 | -12109 | -6.7272 [-6.9145, -6.5361] |
| lora_r69_adapt | six_scene | 9670 | 7493 | +2177 | +1.2094 [+1.0578, +1.3612] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | rtl_6 | clean | 2000 | 12 | 50 | -1.9000 |
| by_receiver | r17 | rtl_6 | clean | 2000 | 9 | 58 | -2.4500 |
| by_receiver | real_gain | pluto_2 | practical_low_urban | 2000 | 134 | 416 | -14.1000 |
| by_receiver | lora_r69_adapt | rtl_6 | clean | 2000 | 12 | 50 | -1.9000 |
| by_transmitter | direct | 8 | practical_low_urban | 3000 | 101 | 312 | -7.0333 |
| by_transmitter | r17 | 7 | clean | 3000 | 19 | 158 | -4.6333 |
| by_transmitter | real_gain | 8 | practical_low_urban | 3000 | 72 | 1038 | -32.2000 |
| by_transmitter | lora_r69_adapt | 8 | practical_low_urban | 3000 | 81 | 446 | -12.1667 |
| by_day | direct | date_unavailable | clean | 30000 | 299 | 365 | -0.2200 |
| by_day | r17 | date_unavailable | clean | 30000 | 336 | 379 | -0.1433 |
| by_day | real_gain | date_unavailable | practical_low_urban | 30000 | 2274 | 5904 | -12.1000 |
| by_day | lora_r69_adapt | date_unavailable | clean | 30000 | 299 | 365 | -0.2200 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

### development_excluded（28800 个物理包）

| 视图 | direct | r17 | real_gain | lora_r69_adapt | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 95.0208% | 94.9410% | 95.3611% | 95.0208% | 94.7951% |
| practical_high | 89.8611% | 54.6007% | 92.6979% | 89.8750% | 89.9757% |
| practical_mid | 82.7083% | 43.0729% | 88.8542% | 82.7535% | 83.6910% |
| practical_low_suburban | 75.6042% | 37.7361% | 84.8160% | 75.5799% | 77.4201% |
| practical_high_urban | 85.6215% | 52.4444% | 89.6007% | 85.6667% | 86.1736% |
| practical_mid_urban | 63.7812% | 35.5903% | 75.1389% | 63.9340% | 65.6458% |
| practical_low_urban | 47.7500% | 27.7465% | 62.1944% | 47.9236% | 50.0521% |
| six_scene | 74.2211% | 41.8652% | 82.2170% | 74.2888% | 75.4931% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 75.4931% | 82.2170% | -6.7240 | 否 |
| practical_low_urban | 50.0521% | 62.1944% | -12.1424 | 否 |
| clean | 94.7951% | 95.3611% | -0.5660 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 299 | 364 | -65 | -0.2257 [-0.3993, -0.0556] |
| r17 | clean | 336 | 378 | -42 | -0.1458 [-0.3403, +0.0279] |
| real_gain | clean | 241 | 404 | -163 | -0.5660 [-0.7431, -0.4028] |
| lora_r69_adapt | clean | 299 | 364 | -65 | -0.2257 [-0.3993, -0.0556] |
| direct | practical_high | 850 | 817 | +33 | +0.1146 [-0.1355, +0.3995] |
| r17 | practical_high | 11031 | 843 | +10188 | +35.3750 [+34.7776, +35.9827] |
| real_gain | practical_high | 559 | 1343 | -784 | -2.7222 [-3.0208, -2.4408] |
| lora_r69_adapt | practical_high | 849 | 820 | +29 | +0.1007 [-0.1493, +0.3924] |
| direct | practical_mid | 1266 | 983 | +283 | +0.9826 [+0.6734, +1.2709] |
| r17 | practical_mid | 12929 | 1231 | +11698 | +40.6181 [+39.9617, +41.2709] |
| real_gain | practical_mid | 833 | 2320 | -1487 | -5.1632 [-5.5695, -4.7778] |
| lora_r69_adapt | practical_mid | 1266 | 996 | +270 | +0.9375 [+0.6215, +1.2223] |
| direct | practical_low_suburban | 1646 | 1123 | +523 | +1.8160 [+1.4375, +2.1529] |
| r17 | practical_low_suburban | 13086 | 1657 | +11429 | +39.6840 [+38.9618, +40.2986] |
| real_gain | practical_low_suburban | 1181 | 3311 | -2130 | -7.3958 [-7.8750, -6.9478] |
| lora_r69_adapt | practical_low_suburban | 1658 | 1128 | +530 | +1.8403 [+1.4513, +2.1807] |
| direct | practical_high_urban | 1033 | 874 | +159 | +0.5521 [+0.2535, +0.8368] |
| r17 | practical_high_urban | 10755 | 1041 | +9714 | +33.7292 [+33.1109, +34.3370] |
| real_gain | practical_high_urban | 733 | 1720 | -987 | -3.4271 [-3.7709, -3.1042] |
| lora_r69_adapt | practical_high_urban | 1048 | 902 | +146 | +0.5069 [+0.2254, +0.8056] |
| direct | practical_mid_urban | 1913 | 1376 | +537 | +1.8646 [+1.5069, +2.2640] |
| r17 | practical_mid_urban | 10713 | 2057 | +8656 | +30.0556 [+29.3437, +30.7188] |
| real_gain | practical_mid_urban | 1601 | 4335 | -2734 | -9.4931 [-9.9828, -8.9790] |
| lora_r69_adapt | practical_mid_urban | 2011 | 1518 | +493 | +1.7118 [+1.3263, +2.1286] |
| direct | practical_low_urban | 2312 | 1649 | +663 | +2.3021 [+1.8889, +2.7222] |
| r17 | practical_low_urban | 9102 | 2678 | +6424 | +22.3056 [+21.6075, +23.0312] |
| real_gain | practical_low_urban | 2181 | 5678 | -3497 | -12.1424 [-12.7260, -11.6075] |
| lora_r69_adapt | practical_low_urban | 2450 | 1837 | +613 | +2.1285 [+1.6700, +2.5521] |
| direct | six_scene | 9020 | 6822 | +2198 | +1.2720 [+1.1232, +1.4208] |
| r17 | six_scene | 67616 | 9507 | +58109 | +33.6279 [+33.2800, +33.9520] |
| real_gain | six_scene | 7088 | 18707 | -11619 | -6.7240 [-6.9329, -6.5324] |
| lora_r69_adapt | six_scene | 9282 | 7201 | +2081 | +1.2043 [+1.0509, +1.3537] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | rtl_6 | clean | 2000 | 12 | 50 | -1.9000 |
| by_receiver | r17 | rtl_6 | clean | 2000 | 9 | 58 | -2.4500 |
| by_receiver | real_gain | pluto_2 | practical_low_urban | 2000 | 134 | 416 | -14.1000 |
| by_receiver | lora_r69_adapt | rtl_6 | clean | 2000 | 12 | 50 | -1.9000 |
| by_transmitter | direct | 8 | practical_low_urban | 2866 | 93 | 298 | -7.1528 |
| by_transmitter | r17 | 7 | clean | 2874 | 19 | 157 | -4.8017 |
| by_transmitter | real_gain | 8 | practical_low_urban | 2866 | 70 | 986 | -31.9609 |
| by_transmitter | lora_r69_adapt | 8 | practical_low_urban | 2866 | 75 | 429 | -12.3517 |
| by_day | direct | date_unavailable | clean | 28800 | 299 | 364 | -0.2257 |
| by_day | r17 | date_unavailable | clean | 28800 | 336 | 378 | -0.1458 |
| by_day | real_gain | date_unavailable | practical_low_urban | 28800 | 2181 | 5678 | -12.1424 |
| by_day | lora_r69_adapt | date_unavailable | clean | 28800 | 299 | 364 | -0.2257 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

## wisig

数据曝光：Historical Main and truth were exposed; prior shared pilot physical IDs are excluded in the subset.

### all_registered（168000 个物理包）

| 视图 | direct | r17 | real_gain | dura_v1 | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 86.5387% | 86.3905% | 85.1988% | 86.6155% | 87.0042% |
| practical_high | 80.6161% | 83.4030% | 79.0804% | 84.3446% | 80.7411% |
| practical_mid | 78.1119% | 81.4048% | 75.9238% | 83.0173% | 78.1060% |
| practical_low_suburban | 75.7440% | 79.5988% | 72.7863% | 81.3196% | 75.5679% |
| practical_high_urban | 77.0548% | 82.0869% | 74.9685% | 83.0494% | 76.7423% |
| practical_mid_urban | 62.8113% | 74.4940% | 58.2768% | 75.7208% | 60.9173% |
| practical_low_urban | 51.5827% | 67.3821% | 45.7012% | 68.8089% | 49.7792% |
| six_scene | 70.9868% | 78.0616% | 67.7895% | 79.3768% | 70.3089% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 70.3089% | 79.3768% | -9.0679 | 否 |
| practical_low_urban | 49.7792% | 68.8089% | -19.0298 | 否 |
| clean | 87.0042% | 86.6155% | +0.3887 | 是 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 4010 | 3228 | +782 | +0.4655 [+0.3666, +0.5608] |
| r17 | clean | 4070 | 3039 | +1031 | +0.6137 [+0.5089, +0.7101] |
| real_gain | clean | 5617 | 2584 | +3033 | +1.8054 [+1.6952, +1.9167] |
| dura_v1 | clean | 4007 | 3354 | +653 | +0.3887 [+0.2851, +0.4893] |
| direct | practical_high | 4922 | 4712 | +210 | +0.1250 [+0.0149, +0.2405] |
| r17 | practical_high | 8392 | 12864 | -4472 | -2.6619 [-2.8226, -2.4898] |
| real_gain | practical_high | 6262 | 3472 | +2790 | +1.6607 [+1.5530, +1.7674] |
| dura_v1 | practical_high | 8067 | 14121 | -6054 | -3.6036 [-3.7745, -3.4292] |
| direct | practical_mid | 5929 | 5939 | -10 | -0.0060 [-0.1417, +0.1232] |
| r17 | practical_mid | 9779 | 15321 | -5542 | -3.2988 [-3.4959, -3.1131] |
| real_gain | practical_mid | 8495 | 4829 | +3666 | +2.1821 [+2.0536, +2.3173] |
| dura_v1 | practical_mid | 9151 | 17402 | -8251 | -4.9113 [-5.1036, -4.7321] |
| direct | practical_low_suburban | 6944 | 7240 | -296 | -0.1762 [-0.3060, -0.0381] |
| r17 | practical_low_suburban | 10765 | 17537 | -6772 | -4.0310 [-4.2304, -3.8428] |
| real_gain | practical_low_suburban | 10984 | 6311 | +4673 | +2.7815 [+2.6303, +2.9339] |
| dura_v1 | practical_low_suburban | 10434 | 20097 | -9663 | -5.7518 [-5.9489, -5.5649] |
| direct | practical_high_urban | 6260 | 6785 | -525 | -0.3125 [-0.4500, -0.1887] |
| r17 | practical_high_urban | 8819 | 17798 | -8979 | -5.3446 [-5.5340, -5.1642] |
| real_gain | practical_high_urban | 8304 | 5324 | +2980 | +1.7738 [+1.6315, +1.9161] |
| dura_v1 | practical_high_urban | 8691 | 19287 | -10596 | -6.3071 [-6.5095, -6.1119] |
| direct | practical_mid_urban | 10843 | 14025 | -3182 | -1.8940 [-2.0859, -1.7250] |
| r17 | practical_mid_urban | 11759 | 34568 | -22809 | -13.5768 [-13.8340, -13.3410] |
| real_gain | practical_mid_urban | 16007 | 11571 | +4436 | +2.6405 [+2.4381, +2.8215] |
| dura_v1 | practical_mid_urban | 12490 | 37360 | -24870 | -14.8036 [-15.0465, -14.5761] |
| direct | practical_low_urban | 14643 | 17673 | -3030 | -1.8036 [-2.0215, -1.5893] |
| r17 | practical_low_urban | 14374 | 43947 | -29573 | -17.6030 [-17.8649, -17.3569] |
| real_gain | practical_low_urban | 21747 | 14896 | +6851 | +4.0780 [+3.8630, +4.3096] |
| dura_v1 | practical_low_urban | 15439 | 47409 | -31970 | -19.0298 [-19.2917, -18.7708] |
| direct | six_scene | 49541 | 56374 | -6833 | -0.6779 [-0.7581, -0.6034] |
| r17 | six_scene | 63888 | 142035 | -78147 | -7.7527 [-7.8781, -7.6424] |
| real_gain | six_scene | 71799 | 46403 | +25396 | +2.5194 [+2.4388, +2.5945] |
| dura_v1 | six_scene | 64272 | 155676 | -91404 | -9.0679 [-9.1978, -8.9553] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | 7-7 | practical_mid_urban | 24000 | 1281 | 2139 | -3.5750 |
| by_receiver | r17 | 8-8 | practical_low_urban | 24000 | 1288 | 6775 | -22.8625 |
| by_receiver | real_gain | 2-1 | clean | 24000 | 133 | 691 | -2.3250 |
| by_receiver | dura_v1 | 8-8 | practical_low_urban | 24000 | 1083 | 7272 | -25.7875 |
| by_transmitter | direct | 1 | practical_low_urban | 28000 | 1770 | 4598 | -10.1000 |
| by_transmitter | r17 | 4 | practical_low_urban | 28000 | 295 | 11423 | -39.7429 |
| by_transmitter | real_gain | 1 | practical_low_urban | 28000 | 2517 | 4016 | -5.3536 |
| by_transmitter | dura_v1 | 4 | practical_low_urban | 28000 | 235 | 11596 | -40.5750 |
| by_day | direct | 2021_03_08 | practical_low_urban | 42000 | 3280 | 4555 | -3.0357 |
| by_day | r17 | 2021_03_08 | practical_low_urban | 42000 | 2832 | 11133 | -19.7643 |
| by_day | real_gain | 2021_03_01 | practical_high | 42000 | 1431 | 915 | +1.2286 |
| by_day | dura_v1 | 2021_03_08 | practical_low_urban | 42000 | 2991 | 12059 | -21.5905 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

### development_excluded（154032 个物理包）

| 视图 | direct | r17 | real_gain | dura_v1 | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 86.2470% | 86.0912% | 84.8999% | 86.3223% | 86.7170% |
| practical_high | 80.4242% | 83.0821% | 78.8641% | 84.0585% | 80.5274% |
| practical_mid | 77.9007% | 81.0708% | 75.7180% | 82.7400% | 77.8656% |
| practical_low_suburban | 75.5376% | 79.3004% | 72.5836% | 81.0072% | 75.3207% |
| practical_high_urban | 76.8542% | 81.7739% | 74.7845% | 82.7640% | 76.5471% |
| practical_mid_urban | 62.6766% | 74.2060% | 58.1554% | 75.4285% | 60.8672% |
| practical_low_urban | 51.5179% | 67.1399% | 45.7275% | 68.5384% | 49.8293% |
| six_scene | 70.8185% | 77.7622% | 67.6389% | 79.0894% | 70.1596% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 70.1596% | 79.0894% | -8.9299 | 否 |
| practical_low_urban | 49.8293% | 68.5384% | -18.7091 | 否 |
| clean | 86.7170% | 86.3223% | +0.3947 | 是 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 3717 | 2993 | +724 | +0.4700 [+0.3571, +0.5746] |
| r17 | clean | 3779 | 2815 | +964 | +0.6258 [+0.5251, +0.7271] |
| real_gain | clean | 5195 | 2396 | +2799 | +1.8172 [+1.7048, +1.9256] |
| dura_v1 | clean | 3715 | 3107 | +608 | +0.3947 [+0.2837, +0.4947] |
| direct | practical_high | 4510 | 4351 | +159 | +0.1032 [-0.0104, +0.2233] |
| r17 | practical_high | 7869 | 11804 | -3935 | -2.5547 [-2.7449, -2.3761] |
| real_gain | practical_high | 5777 | 3215 | +2562 | +1.6633 [+1.5425, +1.7886] |
| dura_v1 | practical_high | 7546 | 12985 | -5439 | -3.5311 [-3.7181, -3.3415] |
| direct | practical_mid | 5456 | 5510 | -54 | -0.0351 [-0.1727, +0.0955] |
| r17 | practical_mid | 9134 | 14071 | -4937 | -3.2052 [-3.3981, -3.0142] |
| real_gain | practical_mid | 7785 | 4477 | +3308 | +2.1476 [+2.0009, +2.2755] |
| dura_v1 | practical_mid | 8508 | 16016 | -7508 | -4.8743 [-5.0691, -4.6763] |
| direct | practical_low_suburban | 6377 | 6711 | -334 | -0.2168 [-0.3571, -0.0798] |
| r17 | practical_low_suburban | 10003 | 16133 | -6130 | -3.9797 [-4.1927, -3.7764] |
| real_gain | practical_low_suburban | 10041 | 5825 | +4216 | +2.7371 [+2.5728, +2.9020] |
| dura_v1 | practical_low_suburban | 9722 | 18481 | -8759 | -5.6865 [-5.9164, -5.4858] |
| direct | practical_high_urban | 5758 | 6231 | -473 | -0.3071 [-0.4480, -0.1740] |
| r17 | practical_high_urban | 8238 | 16289 | -8051 | -5.2268 [-5.4203, -5.0301] |
| real_gain | practical_high_urban | 7622 | 4907 | +2715 | +1.7626 [+1.6230, +1.9055] |
| dura_v1 | practical_high_urban | 8063 | 17639 | -9576 | -6.2169 [-6.4175, -6.0234] |
| direct | practical_mid_urban | 9968 | 12755 | -2787 | -1.8094 [-1.9892, -1.6152] |
| r17 | practical_mid_urban | 10958 | 31504 | -20546 | -13.3388 [-13.6056, -13.0713] |
| real_gain | practical_mid_urban | 14789 | 10612 | +4177 | +2.7118 [+2.5111, +2.9059] |
| dura_v1 | practical_mid_urban | 11650 | 34079 | -22429 | -14.5613 [-14.8249, -14.2989] |
| direct | practical_low_urban | 13531 | 16132 | -2601 | -1.6886 [-1.9049, -1.4581] |
| r17 | practical_low_urban | 13392 | 40056 | -26664 | -17.3107 [-17.5984, -17.0425] |
| real_gain | practical_low_urban | 20031 | 13713 | +6318 | +4.1017 [+3.8732, +4.3297] |
| dura_v1 | practical_low_urban | 14372 | 43190 | -28818 | -18.7091 [-19.0137, -18.4065] |
| direct | six_scene | 45600 | 51690 | -6090 | -0.6590 [-0.7338, -0.5832] |
| r17 | six_scene | 59594 | 129857 | -70263 | -7.6026 [-7.7257, -7.4774] |
| real_gain | six_scene | 66045 | 42749 | +23296 | +2.5207 [+2.4434, +2.6020] |
| dura_v1 | six_scene | 59861 | 142390 | -82529 | -8.9299 [-9.0542, -8.7848] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | 7-7 | practical_mid_urban | 22265 | 1167 | 1957 | -3.5482 |
| by_receiver | r17 | 8-8 | practical_low_urban | 22263 | 1197 | 6272 | -22.7957 |
| by_receiver | real_gain | 2-1 | clean | 22268 | 119 | 647 | -2.3711 |
| by_receiver | dura_v1 | 8-8 | practical_low_urban | 22263 | 1006 | 6713 | -25.6345 |
| by_transmitter | direct | 1 | practical_low_urban | 25977 | 1653 | 4258 | -10.0281 |
| by_transmitter | r17 | 4 | practical_low_urban | 25972 | 277 | 10629 | -39.8583 |
| by_transmitter | real_gain | 1 | practical_low_urban | 25977 | 2358 | 3720 | -5.2431 |
| by_transmitter | dura_v1 | 4 | practical_low_urban | 25972 | 217 | 10779 | -40.6669 |
| by_day | direct | 2021_03_08 | practical_low_urban | 37044 | 2913 | 3970 | -2.8534 |
| by_day | r17 | 2021_03_08 | practical_low_urban | 37044 | 2553 | 9731 | -19.3770 |
| by_day | real_gain | 2021_03_01 | practical_high | 42000 | 1431 | 915 | +1.2286 |
| by_day | dura_v1 | 2021_03_08 | practical_low_urban | 37044 | 2688 | 10498 | -21.0830 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

