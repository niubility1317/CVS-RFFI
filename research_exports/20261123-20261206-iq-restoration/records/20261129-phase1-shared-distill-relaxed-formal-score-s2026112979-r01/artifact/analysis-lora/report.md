# LoRa 单数据集正式测试结果

独立评分后的已冻结预测；百分比差及置信区间单位为百分点。
六景均值对六个 practical 场景等权；其改对、改错为六景包-场景次数之和。
配对区间按接收机分层重采样物理包，并在各视图中共享抽样。

分组文件的 LoRa 发射机标签索引 0 至 9 对应实际发射机 31 至 40；WiSig 发射机标签索引 0 至 5 依次对应 TX 14-10、14-7、20-15、20-19、6-15、8-20。TX 与同名接收机是不同分组。

[完整逐场景准确率](overall.csv) · [各对照配对结果](paired.csv) · [逐接收机、发射机和日期结果](groups.csv)

## 方法、训练和成本

LoRa 8192 点共同结构包含粗恢复、信道作用估计、三个展开先验、相位对齐逐频实增益和逐包松弛 MAP；从随机初始化训练全部恢复器参数，部署时教师不参与推理。

使用合法源 U 通用扰动／clean 配对，冻结 W24 E104/default head 和原生实增益波形教师指导；clean 置信度至少 0.95 时生成伪标签。损失包含识别 KL、伪标签交叉熵、波形教师拟合、间隔约束及 clean 保持。未读取 U 真 TX、源 V 或目标进行训练或权重选择。

| 步数 | Batch | 源 U 曝光 | 伪标签接受 | 间隔接受 | 训练秒数 | 峰值 CUDA 字节 | 恢复参数 | B1 平均时延 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 10000 | 2 | 20000 | 18472 | 11276 | 7806.07 | 2192164352 | 4666163 | 111.198 ms |

LoRa 权重 `runs/20261129-phase1-shared-distill-relaxed-s2026112979-r01/lora/model.pt`。教师历史成本及来源见 `docs/goals/SHARED_FUSION_TEACHER_LINEAGE_20261130.md`；时延为共享 GPU 上源 U 批量 1 恢复加默认头，含输入转换和输出回传，不含权重载入及信道生成。

对应 WiSig 行所用 DURA v1 训练教师资格为 CHECKPOINT_PROVENANCE_UNVERIFIED，WiSig 自动评分已停止；本报告仅评价 LoRa，不能据此宣布双数据集目标达成。历史 Full 和开发样本已曝光，按该背景解释。


## lora

数据曝光：Historical Full and this task's b200_2 positions 0..1199 were exposed.

范围说明：LoRa original fixed DURA v1 checkpoint under LoRa contract unavailable

### all_registered（30000 个物理包）

| 视图 | direct | r17 | real_gain | lora_r69_adapt | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 95.2200% | 95.1433% | 95.5467% | 95.2200% | 93.0000% |
| practical_high | 90.0633% | 54.6667% | 92.9000% | 90.0800% | 81.5433% |
| practical_mid | 82.7700% | 42.9900% | 89.0100% | 82.8167% | 76.3833% |
| practical_low_suburban | 75.6400% | 37.5767% | 84.8667% | 75.6200% | 71.5600% |
| practical_high_urban | 85.7467% | 52.4233% | 89.7733% | 85.7867% | 78.0000% |
| practical_mid_urban | 63.7733% | 35.5533% | 75.1133% | 63.9400% | 60.4833% |
| practical_low_urban | 47.7167% | 27.6400% | 62.1167% | 47.9167% | 46.5933% |
| six_scene | 74.2850% | 41.8083% | 82.2967% | 74.3600% | 69.0939% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 69.0939% | 82.2967% | -13.2028 | 否 |
| practical_low_urban | 46.5933% | 62.1167% | -15.5233 | 否 |
| clean | 93.0000% | 95.5467% | -2.5467 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 389 | 1055 | -666 | -2.2200 [-2.4567, -1.9932] |
| r17 | clean | 459 | 1102 | -643 | -2.1433 [-2.3934, -1.9066] |
| real_gain | clean | 284 | 1048 | -764 | -2.5467 [-2.7767, -2.3066] |
| lora_r69_adapt | clean | 389 | 1055 | -666 | -2.2200 [-2.4567, -1.9932] |
| direct | practical_high | 1026 | 3582 | -2556 | -8.5200 [-8.9634, -8.0799] |
| r17 | practical_high | 10118 | 2055 | +8063 | +26.8767 [+26.2366, +27.5333] |
| real_gain | practical_high | 755 | 4162 | -3407 | -11.3567 [-11.7867, -10.9167] |
| lora_r69_adapt | practical_high | 1023 | 3584 | -2561 | -8.5367 [-8.9801, -8.0899] |
| direct | practical_mid | 1337 | 3253 | -1916 | -6.3867 [-6.8333, -5.9632] |
| r17 | practical_mid | 12322 | 2304 | +10018 | +33.3933 [+32.6764, +34.0838] |
| real_gain | practical_mid | 1009 | 4797 | -3788 | -12.6267 [-13.1067, -12.1333] |
| lora_r69_adapt | practical_mid | 1345 | 3275 | -1930 | -6.4333 [-6.8967, -6.0232] |
| direct | practical_low_suburban | 1631 | 2855 | -1224 | -4.0800 [-4.5200, -3.6600] |
| r17 | practical_low_suburban | 12752 | 2557 | +10195 | +33.9833 [+33.2400, +34.6935] |
| real_gain | practical_low_suburban | 1299 | 5291 | -3992 | -13.3067 [-13.8334, -12.8066] |
| lora_r69_adapt | practical_low_suburban | 1659 | 2877 | -1218 | -4.0600 [-4.5167, -3.6466] |
| direct | practical_high_urban | 1157 | 3481 | -2324 | -7.7467 [-8.1767, -7.2733] |
| r17 | practical_high_urban | 9995 | 2322 | +7673 | +25.5767 [+24.8533, +26.2303] |
| real_gain | practical_high_urban | 972 | 4504 | -3532 | -11.7733 [-12.2300, -11.3000] |
| lora_r69_adapt | practical_high_urban | 1179 | 3515 | -2336 | -7.7867 [-8.2003, -7.3133] |
| direct | practical_mid_urban | 1745 | 2732 | -987 | -3.2900 [-3.7135, -2.8333] |
| r17 | practical_mid_urban | 10372 | 2893 | +7479 | +24.9300 [+24.2699, +25.6468] |
| real_gain | practical_mid_urban | 1728 | 6117 | -4389 | -14.6300 [-15.1067, -14.0297] |
| lora_r69_adapt | practical_mid_urban | 1860 | 2897 | -1037 | -3.4567 [-3.8836, -2.9833] |
| direct | practical_low_urban | 1906 | 2243 | -337 | -1.1233 [-1.5234, -0.6966] |
| r17 | practical_low_urban | 8944 | 3258 | +5686 | +18.9533 [+18.3032, +19.6767] |
| real_gain | practical_low_urban | 2210 | 6867 | -4657 | -15.5233 [-16.1001, -14.8996] |
| lora_r69_adapt | practical_low_urban | 2055 | 2452 | -397 | -1.3233 [-1.7735, -0.8766] |
| direct | six_scene | 8802 | 18146 | -9344 | -5.1911 [-5.4156, -4.9316] |
| r17 | six_scene | 64503 | 15389 | +49114 | +27.2856 [+26.9121, +27.7035] |
| real_gain | six_scene | 7973 | 31738 | -23765 | -13.2028 [-13.4494, -12.9133] |
| lora_r69_adapt | six_scene | 9121 | 18600 | -9479 | -5.2661 [-5.4884, -5.0028] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | b200_2 | practical_high | 2000 | 28 | 408 | -19.0000 |
| by_receiver | r17 | rtl_6 | clean | 2000 | 5 | 168 | -8.1500 |
| by_receiver | real_gain | b200_2 | practical_high | 2000 | 10 | 459 | -22.4500 |
| by_receiver | lora_r69_adapt | b200_2 | practical_high | 2000 | 27 | 408 | -19.0500 |
| by_transmitter | direct | 3 | practical_high | 3000 | 20 | 1385 | -45.5000 |
| by_transmitter | r17 | 7 | clean | 3000 | 11 | 425 | -13.8000 |
| by_transmitter | real_gain | 3 | practical_high | 3000 | 17 | 1434 | -47.2333 |
| by_transmitter | lora_r69_adapt | 3 | practical_high | 3000 | 19 | 1385 | -45.5333 |
| by_day | direct | date_unavailable | practical_high | 30000 | 1026 | 3582 | -8.5200 |
| by_day | r17 | date_unavailable | clean | 30000 | 459 | 1102 | -2.1433 |
| by_day | real_gain | date_unavailable | practical_low_urban | 30000 | 2210 | 6867 | -15.5233 |
| by_day | lora_r69_adapt | date_unavailable | practical_high | 30000 | 1023 | 3584 | -8.5367 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

### development_excluded（28800 个物理包）

| 视图 | direct | r17 | real_gain | lora_r69_adapt | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 95.0208% | 94.9410% | 95.3611% | 95.0208% | 92.7500% |
| practical_high | 89.8611% | 54.6007% | 92.6979% | 89.8750% | 81.8125% |
| practical_mid | 82.7083% | 43.0729% | 88.8542% | 82.7535% | 76.6493% |
| practical_low_suburban | 75.6042% | 37.7361% | 84.8160% | 75.5799% | 71.8611% |
| practical_high_urban | 85.6215% | 52.4444% | 89.6007% | 85.6667% | 78.2118% |
| practical_mid_urban | 63.7812% | 35.5903% | 75.1389% | 63.9340% | 60.6771% |
| practical_low_urban | 47.7500% | 27.7465% | 62.1944% | 47.9236% | 46.6806% |
| six_scene | 74.2211% | 41.8652% | 82.2170% | 74.2888% | 69.3154% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 69.3154% | 82.2170% | -12.9016 | 否 |
| practical_low_urban | 46.6806% | 62.1944% | -15.5139 | 否 |
| clean | 92.7500% | 95.3611% | -2.6111 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 389 | 1043 | -654 | -2.2708 [-2.5382, -2.0276] |
| r17 | clean | 459 | 1090 | -631 | -2.1910 [-2.4757, -1.9201] |
| real_gain | clean | 284 | 1036 | -752 | -2.6111 [-2.8715, -2.3681] |
| lora_r69_adapt | clean | 389 | 1043 | -654 | -2.2708 [-2.5382, -2.0276] |
| direct | practical_high | 1014 | 3332 | -2318 | -8.0486 [-8.5035, -7.6179] |
| r17 | practical_high | 9743 | 1906 | +7837 | +27.2118 [+26.5276, +27.8579] |
| real_gain | practical_high | 749 | 3884 | -3135 | -10.8854 [-11.3472, -10.4826] |
| lora_r69_adapt | practical_high | 1011 | 3333 | -2322 | -8.0625 [-8.5176, -7.6249] |
| direct | practical_mid | 1291 | 3036 | -1745 | -6.0590 [-6.5140, -5.6493] |
| r17 | practical_mid | 11829 | 2159 | +9670 | +33.5764 [+32.8567, +34.2711] |
| real_gain | practical_mid | 991 | 4506 | -3515 | -12.2049 [-12.7083, -11.7152] |
| lora_r69_adapt | practical_mid | 1300 | 3058 | -1758 | -6.1042 [-6.5592, -5.6875] |
| direct | practical_low_suburban | 1583 | 2661 | -1078 | -3.7431 [-4.1911, -3.3056] |
| r17 | practical_low_suburban | 12237 | 2409 | +9828 | +34.1250 [+33.3922, +34.8827] |
| real_gain | practical_low_suburban | 1266 | 4997 | -3731 | -12.9549 [-13.4793, -12.4234] |
| lora_r69_adapt | practical_low_suburban | 1610 | 2681 | -1071 | -3.7188 [-4.1739, -3.2846] |
| direct | practical_high_urban | 1125 | 3259 | -2134 | -7.4097 [-7.8611, -6.9618] |
| r17 | practical_high_urban | 9599 | 2178 | +7421 | +25.7674 [+25.0971, +26.4584] |
| real_gain | practical_high_urban | 952 | 4232 | -3280 | -11.3889 [-11.8719, -10.8993] |
| lora_r69_adapt | practical_high_urban | 1145 | 3292 | -2147 | -7.4549 [-7.9029, -7.0168] |
| direct | practical_mid_urban | 1682 | 2576 | -894 | -3.1042 [-3.5625, -2.6528] |
| r17 | practical_mid_urban | 9968 | 2743 | +7225 | +25.0868 [+24.3471, +25.7570] |
| real_gain | practical_mid_urban | 1662 | 5827 | -4165 | -14.4618 [-15.0452, -13.8924] |
| lora_r69_adapt | practical_mid_urban | 1793 | 2731 | -938 | -3.2569 [-3.7223, -2.7673] |
| direct | practical_low_urban | 1832 | 2140 | -308 | -1.0694 [-1.5035, -0.6387] |
| r17 | practical_low_urban | 8578 | 3125 | +5453 | +18.9340 [+18.2287, +19.6772] |
| real_gain | practical_low_urban | 2129 | 6597 | -4468 | -15.5139 [-16.1563, -14.9131] |
| lora_r69_adapt | practical_low_urban | 1984 | 2342 | -358 | -1.2431 [-1.6633, -0.8123] |
| direct | six_scene | 8527 | 17004 | -8477 | -4.9057 [-5.1453, -4.6759] |
| r17 | six_scene | 61954 | 14520 | +47434 | +27.4502 [+27.0564, +27.8328] |
| real_gain | six_scene | 7749 | 30043 | -22294 | -12.9016 [-13.1736, -12.6387] |
| lora_r69_adapt | six_scene | 8843 | 17437 | -8594 | -4.9734 [-5.2189, -4.7390] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | b200_2 | practical_high | 800 | 16 | 158 | -17.7500 |
| by_receiver | r17 | rtl_6 | clean | 2000 | 5 | 168 | -8.1500 |
| by_receiver | real_gain | b200_2 | practical_high_urban | 800 | 12 | 192 | -22.5000 |
| by_receiver | lora_r69_adapt | b200_2 | practical_high | 800 | 15 | 157 | -17.7500 |
| by_transmitter | direct | 3 | practical_high | 2890 | 19 | 1319 | -44.9827 |
| by_transmitter | r17 | 7 | clean | 2874 | 11 | 423 | -14.3354 |
| by_transmitter | real_gain | 3 | practical_high | 2890 | 16 | 1369 | -46.8166 |
| by_transmitter | lora_r69_adapt | 3 | practical_high | 2890 | 18 | 1319 | -45.0173 |
| by_day | direct | date_unavailable | practical_high | 28800 | 1014 | 3332 | -8.0486 |
| by_day | r17 | date_unavailable | clean | 28800 | 459 | 1090 | -2.1910 |
| by_day | real_gain | date_unavailable | practical_low_urban | 28800 | 2129 | 6597 | -15.5139 |
| by_day | lora_r69_adapt | date_unavailable | practical_high | 28800 | 1011 | 3333 | -8.0625 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。



## 六景分组退化补充

相对同包实增益，六景均值降幅最大的接收机为 b200_2：63.6583% 对 84.2250%，下降 20.5667 个百分点，改对 388 次、改错 2856 次。降幅最大的发射机为 34：39.9722% 对 73.9222%，下降 33.9500 个百分点，改对 792 次、改错 6903 次。这里的改对／改错按六景包-场景计数；两组为读取测试后选出的描述性结果，未作多重比较校正。LoRa 档案未提供逐包日期。
