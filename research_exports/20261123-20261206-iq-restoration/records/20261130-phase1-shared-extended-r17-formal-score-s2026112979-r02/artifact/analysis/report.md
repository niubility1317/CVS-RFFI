# 双数据集正式测试结果

独立评分后的已冻结预测；百分比差及置信区间单位为百分点。
六景均值对六个 practical 场景等权；其改对、改错为六景包-场景次数之和。
配对区间按接收机分层重采样物理包，并在各视图中共享抽样。

分组文件的 LoRa 发射机标签索引 0 至 9 对应实际发射机 31 至 40；WiSig 发射机标签索引 0 至 5 依次对应 TX 14-10、14-7、20-15、20-19、6-15、8-20。TX 与同名接收机是不同分组。

[完整逐场景准确率](overall.csv) · [各对照配对结果](paired.csv) · [逐接收机、发射机和日期结果](groups.csv)

## 方法、训练和成本

两数据集共享粗恢复、信道作用估计、三个展开先验、相位对齐逐频实增益与逐包松弛 MAP 求解；LoRa 为 8192 点，WiSig 为 256 点，分别从随机初始化训练全部恢复参数。

LoRa 和 WiSig 从随机初始化独立训练相同结构。LoRa 使用原生实增益教师；WiSig 使用目标访问前由源验证规则选择的 R17 波形教师，DURA v1 仅作为冻结评测对照。原使用 DURA v1 教师的 WiSig 行因来源资格未核实而保留但不用于本版。

合法源 U 通用扰动／clean 同包训练；冻结识别器与各数据集原恢复教师共同指导，教师只在训练时使用。clean 识别器置信度至少 0.95 时生成伪标签；分类间隔约束仅用于恢复教师与伪标签一致的包。损失包含 clean 与恢复教师识别 KL、伪标签交叉熵、波形教师拟合、分类间隔及 clean 保持。未使用 U 真 TX、源 V 或目标信息训练或选择权重。

| 数据集 | 识别教师 | 恢复教师 | 步数 | Batch | 训练秒数 | 峰值 CUDA 字节 | 恢复参数 | 伪标签接受 / 曝光 | 间隔接受 / 曝光 | B1 时延 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| lora | LoRa W24 E104 | LoRa native real gain | 36000 | 4 | 33076.29 | 4244732416 | 4666163 | 132382 / 144000 | 80912 / 144000 | 128.880 ms |
| wisig | WiSig Tri-SIG-TIME SSL F0 default head | WiSig source-selected R17 | 36000 | 16 | 31268.19 | 645571072 | 4666163 | 528034 / 576000 | 303935 / 576000 | 119.163 ms |

权重：LoRa `runs/20261130-phase1-shared-extended-s2026112979-r01/lora/model.pt`；WiSig `runs/20261130-phase1-shared-extended-wisig-r17-s2026112979-r02/wisig/model.pt`。训练耗时不含两类教师的历史训练成本。

教师来源、已有标签和伪标签知识及可核实的历史预算见 `docs/goals/SHARED_FUSION_TEACHER_LINEAGE_20261130.md`；未核全的上游耗时保持未知。

目标历史 Full、此前筛查和正式成绩在定义本候选前已曝光；完整样本和排除本任务部分开发包另列，均须结合该曝光背景解读。时延为共享 GPU 上同步批量 1 恢复加默认头，含输入转换及输出回传，不含 checkpoint 载入与信道生成。


## lora

数据曝光：Historical Full and this task's b200_2 positions 0..1199 were exposed.

范围说明：LoRa original fixed DURA v1 checkpoint under LoRa contract unavailable

### all_registered（30000 个物理包）

| 视图 | direct | r17 | real_gain | lora_r69_adapt | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 95.2200% | 95.1433% | 95.5467% | 95.2200% | 94.6733% |
| practical_high | 90.0633% | 54.6667% | 92.9000% | 90.0800% | 82.7700% |
| practical_mid | 82.7700% | 42.9900% | 89.0100% | 82.8167% | 77.5900% |
| practical_low_suburban | 75.6400% | 37.5767% | 84.8667% | 75.6200% | 72.9567% |
| practical_high_urban | 85.7467% | 52.4233% | 89.7733% | 85.7867% | 79.5100% |
| practical_mid_urban | 63.7733% | 35.5533% | 75.1133% | 63.9400% | 62.2633% |
| practical_low_urban | 47.7167% | 27.6400% | 62.1167% | 47.9167% | 49.0767% |
| six_scene | 74.2850% | 41.8083% | 82.2967% | 74.3600% | 70.6944% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 70.6944% | 82.2967% | -11.6022 | 否 |
| practical_low_urban | 49.0767% | 62.1167% | -13.0400 | 否 |
| clean | 94.6733% | 95.5467% | -0.8733 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 285 | 449 | -164 | -0.5467 [-0.7201, -0.3700] |
| r17 | clean | 327 | 468 | -141 | -0.4700 [-0.6500, -0.2867] |
| real_gain | clean | 225 | 487 | -262 | -0.8733 [-1.0468, -0.7000] |
| lora_r69_adapt | clean | 285 | 449 | -164 | -0.5467 [-0.7201, -0.3700] |
| direct | practical_high | 1307 | 3495 | -2188 | -7.2933 [-7.7267, -6.8400] |
| r17 | practical_high | 10249 | 1818 | +8431 | +28.1033 [+27.4798, +28.7701] |
| real_gain | practical_high | 849 | 3888 | -3039 | -10.1300 [-10.5568, -9.6966] |
| lora_r69_adapt | practical_high | 1302 | 3495 | -2193 | -7.3100 [-7.7533, -6.8567] |
| direct | practical_mid | 1867 | 3421 | -1554 | -5.1800 [-5.6168, -4.7200] |
| r17 | practical_mid | 12619 | 2239 | +10380 | +34.6000 [+33.8966, +35.3068] |
| real_gain | practical_mid | 1079 | 4505 | -3426 | -11.4200 [-11.8767, -10.9629] |
| lora_r69_adapt | practical_mid | 1867 | 3435 | -1568 | -5.2267 [-5.6736, -4.7732] |
| direct | practical_low_suburban | 2463 | 3268 | -805 | -2.6833 [-3.2300, -2.2166] |
| r17 | practical_low_suburban | 13079 | 2465 | +10614 | +35.3800 [+34.6466, +36.0834] |
| real_gain | practical_low_suburban | 1359 | 4932 | -3573 | -11.9100 [-12.4300, -11.4563] |
| lora_r69_adapt | practical_low_suburban | 2475 | 3274 | -799 | -2.6633 [-3.1968, -2.1932] |
| direct | practical_high_urban | 1574 | 3445 | -1871 | -6.2367 [-6.6833, -5.7500] |
| r17 | practical_high_urban | 10075 | 1949 | +8126 | +27.0867 [+26.4199, +27.7201] |
| real_gain | practical_high_urban | 1029 | 4108 | -3079 | -10.2633 [-10.7235, -9.8032] |
| lora_r69_adapt | practical_high_urban | 1575 | 3458 | -1883 | -6.2767 [-6.7200, -5.7932] |
| direct | practical_mid_urban | 2953 | 3406 | -453 | -1.5100 [-2.0533, -1.0200] |
| r17 | practical_mid_urban | 10730 | 2717 | +8013 | +26.7100 [+26.0233, +27.3967] |
| real_gain | practical_mid_urban | 1833 | 5688 | -3855 | -12.8500 [-13.3900, -12.3166] |
| lora_r69_adapt | practical_mid_urban | 2959 | 3462 | -503 | -1.6767 [-2.2069, -1.1899] |
| direct | practical_low_urban | 3573 | 3165 | +408 | +1.3600 [+0.8266, +1.8734] |
| r17 | practical_low_urban | 9522 | 3091 | +6431 | +21.4367 [+20.7632, +22.0668] |
| real_gain | practical_low_urban | 2382 | 6294 | -3912 | -13.0400 [-13.6001, -12.4532] |
| lora_r69_adapt | practical_low_urban | 3604 | 3256 | +348 | +1.1600 [+0.6365, +1.6900] |
| direct | six_scene | 13737 | 20200 | -6463 | -3.5906 [-3.8434, -3.3348] |
| r17 | six_scene | 66274 | 14279 | +51995 | +28.8861 [+28.5071, +29.2619] |
| real_gain | six_scene | 8531 | 29415 | -20884 | -11.6022 [-11.8562, -11.3411] |
| lora_r69_adapt | six_scene | 13782 | 20380 | -6598 | -3.6656 [-3.9178, -3.4005] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | b200_2 | practical_high | 2000 | 51 | 389 | -16.9000 |
| by_receiver | r17 | rtl_6 | clean | 2000 | 12 | 64 | -2.6000 |
| by_receiver | real_gain | b200_2 | practical_high | 2000 | 11 | 418 | -20.3500 |
| by_receiver | lora_r69_adapt | b200_2 | practical_high | 2000 | 50 | 389 | -16.9500 |
| by_transmitter | direct | 3 | practical_high | 3000 | 15 | 1625 | -53.6667 |
| by_transmitter | r17 | 3 | practical_mid | 3000 | 372 | 808 | -14.5333 |
| by_transmitter | real_gain | 3 | practical_high | 3000 | 13 | 1675 | -55.4000 |
| by_transmitter | lora_r69_adapt | 3 | practical_high | 3000 | 14 | 1625 | -53.7000 |
| by_day | direct | date_unavailable | practical_high | 30000 | 1307 | 3495 | -7.2933 |
| by_day | r17 | date_unavailable | clean | 30000 | 327 | 468 | -0.4700 |
| by_day | real_gain | date_unavailable | practical_low_urban | 30000 | 2382 | 6294 | -13.0400 |
| by_day | lora_r69_adapt | date_unavailable | practical_high | 30000 | 1302 | 3495 | -7.3100 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

### development_excluded（28800 个物理包）

| 视图 | direct | r17 | real_gain | lora_r69_adapt | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 95.0208% | 94.9410% | 95.3611% | 95.0208% | 94.4653% |
| practical_high | 89.8611% | 54.6007% | 92.6979% | 89.8750% | 83.0208% |
| practical_mid | 82.7083% | 43.0729% | 88.8542% | 82.7535% | 77.8333% |
| practical_low_suburban | 75.6042% | 37.7361% | 84.8160% | 75.5799% | 73.1458% |
| practical_high_urban | 85.6215% | 52.4444% | 89.6007% | 85.6667% | 79.7222% |
| practical_mid_urban | 63.7812% | 35.5903% | 75.1389% | 63.9340% | 62.4931% |
| practical_low_urban | 47.7500% | 27.7465% | 62.1944% | 47.9236% | 49.2326% |
| six_scene | 74.2211% | 41.8652% | 82.2170% | 74.2888% | 70.9080% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 70.9080% | 82.2170% | -11.3090 | 否 |
| practical_low_urban | 49.2326% | 62.1944% | -12.9618 | 否 |
| clean | 94.4653% | 95.3611% | -0.8958 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 285 | 445 | -160 | -0.5556 [-0.7363, -0.3646] |
| r17 | clean | 327 | 464 | -137 | -0.4757 [-0.6528, -0.2846] |
| real_gain | clean | 225 | 483 | -258 | -0.8958 [-1.0730, -0.7222] |
| lora_r69_adapt | clean | 285 | 445 | -160 | -0.5556 [-0.7363, -0.3646] |
| direct | practical_high | 1283 | 3253 | -1970 | -6.8403 [-7.2708, -6.3750] |
| r17 | practical_high | 9861 | 1676 | +8185 | +28.4201 [+27.7465, +29.0453] |
| real_gain | practical_high | 842 | 3629 | -2787 | -9.6771 [-10.1043, -9.2152] |
| lora_r69_adapt | practical_high | 1278 | 3252 | -1974 | -6.8542 [-7.2848, -6.3991] |
| direct | practical_mid | 1802 | 3206 | -1404 | -4.8750 [-5.3438, -4.4061] |
| r17 | practical_mid | 12114 | 2103 | +10011 | +34.7604 [+34.0902, +35.4619] |
| real_gain | practical_mid | 1055 | 4229 | -3174 | -11.0208 [-11.4760, -10.5451] |
| lora_r69_adapt | practical_mid | 1802 | 3219 | -1417 | -4.9201 [-5.3925, -4.4339] |
| direct | practical_low_suburban | 2377 | 3085 | -708 | -2.4583 [-2.9514, -1.9513] |
| r17 | practical_low_suburban | 12532 | 2334 | +10198 | +35.4097 [+34.6979, +36.1181] |
| real_gain | practical_low_suburban | 1316 | 4677 | -3361 | -11.6701 [-12.1737, -11.1596] |
| lora_r69_adapt | practical_low_suburban | 2389 | 3090 | -701 | -2.4340 [-2.9306, -1.9306] |
| direct | practical_high_urban | 1531 | 3230 | -1699 | -5.8993 [-6.3715, -5.4686] |
| r17 | practical_high_urban | 9668 | 1812 | +7856 | +27.2778 [+26.6181, +27.9308] |
| real_gain | practical_high_urban | 1011 | 3856 | -2845 | -9.8785 [-10.3581, -9.4722] |
| lora_r69_adapt | practical_high_urban | 1532 | 3244 | -1712 | -5.9444 [-6.4063, -5.4998] |
| direct | practical_mid_urban | 2840 | 3211 | -371 | -1.2882 [-1.8264, -0.7603] |
| r17 | practical_mid_urban | 10317 | 2569 | +7748 | +26.9028 [+26.1770, +27.5278] |
| real_gain | practical_mid_urban | 1768 | 5410 | -3642 | -12.6458 [-13.2014, -12.0660] |
| lora_r69_adapt | practical_mid_urban | 2848 | 3263 | -415 | -1.4410 [-1.9863, -0.9165] |
| direct | practical_low_urban | 3451 | 3024 | +427 | +1.4826 [+0.9651, +2.0000] |
| r17 | practical_low_urban | 9150 | 2962 | +6188 | +21.4861 [+20.7568, +22.1982] |
| real_gain | practical_low_urban | 2288 | 6021 | -3733 | -12.9618 [-13.5556, -12.4096] |
| lora_r69_adapt | practical_low_urban | 3486 | 3109 | +377 | +1.3090 [+0.7742, +1.8302] |
| direct | six_scene | 13284 | 19009 | -5725 | -3.3131 [-3.5909, -3.0491] |
| r17 | six_scene | 63642 | 13456 | +50186 | +29.0428 [+28.6394, +29.4121] |
| real_gain | six_scene | 8280 | 27822 | -19542 | -11.3090 [-11.5851, -11.0503] |
| lora_r69_adapt | six_scene | 13335 | 19177 | -5842 | -3.3808 [-3.6536, -3.1117] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | b200_mini_2 | practical_high | 2000 | 50 | 361 | -15.5500 |
| by_receiver | r17 | rtl_6 | clean | 2000 | 12 | 64 | -2.6000 |
| by_receiver | real_gain | b200_2 | practical_high_urban | 800 | 9 | 175 | -20.7500 |
| by_receiver | lora_r69_adapt | b200_2 | practical_high_urban | 800 | 26 | 152 | -15.7500 |
| by_transmitter | direct | 3 | practical_high | 2890 | 15 | 1547 | -53.0104 |
| by_transmitter | r17 | 3 | practical_mid | 2890 | 362 | 772 | -14.1869 |
| by_transmitter | real_gain | 3 | practical_high | 2890 | 13 | 1598 | -54.8443 |
| by_transmitter | lora_r69_adapt | 3 | practical_high | 2890 | 14 | 1547 | -53.0450 |
| by_day | direct | date_unavailable | practical_high | 28800 | 1283 | 3253 | -6.8403 |
| by_day | r17 | date_unavailable | clean | 28800 | 327 | 464 | -0.4757 |
| by_day | real_gain | date_unavailable | practical_low_urban | 28800 | 2288 | 6021 | -12.9618 |
| by_day | lora_r69_adapt | date_unavailable | practical_high | 28800 | 1278 | 3252 | -6.8542 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

## wisig

数据曝光：Historical Main and truth were exposed; prior shared pilot physical IDs are excluded in the subset.

### all_registered（168000 个物理包）

| 视图 | direct | r17 | real_gain | dura_v1 | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 86.5387% | 86.3905% | 85.1988% | 86.6155% | 84.4042% |
| practical_high | 80.6161% | 83.4030% | 79.0804% | 84.3446% | 65.6839% |
| practical_mid | 78.1119% | 81.4048% | 75.9238% | 83.0173% | 63.7042% |
| practical_low_suburban | 75.7440% | 79.5988% | 72.7863% | 81.3196% | 61.7042% |
| practical_high_urban | 77.0548% | 82.0869% | 74.9685% | 83.0494% | 62.5583% |
| practical_mid_urban | 62.8113% | 74.4940% | 58.2768% | 75.7208% | 51.1411% |
| practical_low_urban | 51.5827% | 67.3821% | 45.7012% | 68.8089% | 43.0125% |
| six_scene | 70.9868% | 78.0616% | 67.7895% | 79.3768% | 57.9674% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 57.9674% | 79.3768% | -21.4094 | 否 |
| practical_low_urban | 43.0125% | 68.8089% | -25.7964 | 否 |
| clean | 84.4042% | 86.6155% | -2.2113 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 1990 | 5576 | -3586 | -2.1345 [-2.2286, -2.0369] |
| r17 | clean | 1976 | 5313 | -3337 | -1.9863 [-2.0786, -1.8899] |
| real_gain | clean | 3290 | 4625 | -1335 | -0.7946 [-0.8881, -0.6875] |
| dura_v1 | clean | 1997 | 5712 | -3715 | -2.2113 [-2.3107, -2.1107] |
| direct | practical_high | 4092 | 29178 | -25086 | -14.9321 [-15.1215, -14.7321] |
| r17 | practical_high | 4181 | 33949 | -29768 | -17.7190 [-17.9197, -17.4958] |
| real_gain | practical_high | 4834 | 27340 | -22506 | -13.3964 [-13.5858, -13.1946] |
| dura_v1 | practical_high | 4544 | 35894 | -31350 | -18.6607 [-18.8584, -18.4375] |
| direct | practical_mid | 5469 | 29674 | -24205 | -14.4077 [-14.6156, -14.2018] |
| r17 | practical_mid | 5180 | 34917 | -29737 | -17.7006 [-17.9238, -17.4880] |
| real_gain | practical_mid | 7146 | 27675 | -20529 | -12.2196 [-12.4375, -12.0214] |
| dura_v1 | practical_mid | 5984 | 38430 | -32446 | -19.3131 [-19.5554, -19.0940] |
| direct | practical_low_suburban | 6975 | 30562 | -23587 | -14.0399 [-14.2637, -13.8255] |
| r17 | practical_low_suburban | 6133 | 36196 | -30063 | -17.8946 [-18.1186, -17.6744] |
| real_gain | practical_low_suburban | 9750 | 28368 | -18618 | -11.0821 [-11.3185, -10.8619] |
| dura_v1 | practical_low_suburban | 7527 | 40481 | -32954 | -19.6155 [-19.8583, -19.3815] |
| direct | practical_high_urban | 5209 | 29563 | -24354 | -14.4964 [-14.6929, -14.2845] |
| r17 | practical_high_urban | 4753 | 37561 | -32808 | -19.5286 [-19.7458, -19.3107] |
| real_gain | practical_high_urban | 6552 | 27401 | -20849 | -12.4101 [-12.6101, -12.2023] |
| dura_v1 | practical_high_urban | 5398 | 39823 | -34425 | -20.4911 [-20.7132, -20.2714] |
| direct | practical_mid_urban | 10102 | 29708 | -19606 | -11.6702 [-11.9065, -11.4381] |
| r17 | practical_mid_urban | 8258 | 47491 | -39233 | -23.3530 [-23.5941, -23.1166] |
| real_gain | practical_mid_urban | 14823 | 26811 | -11988 | -7.1357 [-7.3697, -6.8928] |
| dura_v1 | practical_mid_urban | 9806 | 51100 | -41294 | -24.5798 [-24.8316, -24.3250] |
| direct | practical_low_urban | 14264 | 28662 | -14398 | -8.5702 [-8.8113, -8.3339] |
| r17 | practical_low_urban | 11217 | 52158 | -40941 | -24.3696 [-24.6358, -24.1047] |
| real_gain | practical_low_urban | 20970 | 25487 | -4517 | -2.6887 [-2.9339, -2.4345] |
| dura_v1 | practical_low_urban | 13545 | 56883 | -43338 | -25.7964 [-26.0793, -25.5314] |
| direct | six_scene | 46111 | 177347 | -131236 | -13.0194 [-13.1632, -12.8851] |
| r17 | six_scene | 39722 | 242272 | -202550 | -20.0942 [-20.2421, -19.9459] |
| real_gain | six_scene | 64075 | 163082 | -99007 | -9.8221 [-9.9645, -9.6818] |
| dura_v1 | six_scene | 46804 | 262611 | -215807 | -21.4094 [-21.5721, -21.2588] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | 8-8 | practical_high | 24000 | 100 | 4898 | -19.9917 |
| by_receiver | r17 | 8-8 | practical_low_urban | 24000 | 697 | 8498 | -32.5042 |
| by_receiver | real_gain | 8-8 | practical_high | 24000 | 101 | 4782 | -19.5042 |
| by_receiver | dura_v1 | 8-8 | practical_low_urban | 24000 | 742 | 9245 | -35.4292 |
| by_transmitter | direct | 1 | practical_high | 28000 | 45 | 14401 | -51.2714 |
| by_transmitter | r17 | 1 | practical_high | 28000 | 216 | 13657 | -48.0036 |
| by_transmitter | real_gain | 1 | practical_high | 28000 | 50 | 12457 | -44.3107 |
| by_transmitter | dura_v1 | 1 | practical_high | 28000 | 247 | 14566 | -51.1393 |
| by_day | direct | 2021_03_08 | practical_high | 42000 | 702 | 7708 | -16.6810 |
| by_day | r17 | 2021_03_08 | practical_low_urban | 42000 | 2134 | 13264 | -26.5000 |
| by_day | real_gain | 2021_03_08 | practical_high | 42000 | 826 | 7137 | -15.0262 |
| by_day | dura_v1 | 2021_03_08 | practical_low_urban | 42000 | 2612 | 14509 | -28.3262 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

### development_excluded（154032 个物理包）

| 视图 | direct | r17 | real_gain | dura_v1 | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 86.2470% | 86.0912% | 84.8999% | 86.3223% | 84.1104% |
| practical_high | 80.4242% | 83.0821% | 78.8641% | 84.0585% | 66.0363% |
| practical_mid | 77.9007% | 81.0708% | 75.7180% | 82.7400% | 64.0231% |
| practical_low_suburban | 75.5376% | 79.3004% | 72.5836% | 81.0072% | 62.0443% |
| practical_high_urban | 76.8542% | 81.7739% | 74.7845% | 82.7640% | 62.9233% |
| practical_mid_urban | 62.6766% | 74.2060% | 58.1554% | 75.4285% | 51.4107% |
| practical_low_urban | 51.5179% | 67.1399% | 45.7275% | 68.5384% | 43.2813% |
| six_scene | 70.8185% | 77.7622% | 67.6389% | 79.0894% | 58.2865% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 58.2865% | 79.0894% | -20.8029 | 否 |
| practical_low_urban | 43.2813% | 68.5384% | -25.2571 | 否 |
| clean | 84.1104% | 86.3223% | -2.2119 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 1847 | 5138 | -3291 | -2.1366 [-2.2443, -2.0365] |
| r17 | clean | 1836 | 4887 | -3051 | -1.9808 [-2.0833, -1.8788] |
| real_gain | clean | 3053 | 4269 | -1216 | -0.7894 [-0.8927, -0.6862] |
| dura_v1 | clean | 1853 | 5260 | -3407 | -2.2119 [-2.3183, -2.1105] |
| direct | practical_high | 3806 | 25968 | -22162 | -14.3879 [-14.5984, -14.1898] |
| r17 | practical_high | 3930 | 30186 | -26256 | -17.0458 [-17.2653, -16.8257] |
| real_gain | practical_high | 4502 | 24261 | -19759 | -12.8279 [-13.0447, -12.6226] |
| dura_v1 | practical_high | 4232 | 31992 | -27760 | -18.0222 [-18.2371, -17.7898] |
| direct | practical_mid | 5040 | 26416 | -21376 | -13.8776 [-14.1023, -13.6738] |
| r17 | practical_mid | 4829 | 31088 | -26259 | -17.0478 [-17.2868, -16.8199] |
| real_gain | practical_mid | 6596 | 24610 | -18014 | -11.6950 [-11.9125, -11.4839] |
| dura_v1 | practical_mid | 5540 | 34370 | -28830 | -18.7169 [-18.9274, -18.4786] |
| direct | practical_low_suburban | 6474 | 27258 | -20784 | -13.4933 [-13.7219, -13.2635] |
| r17 | practical_low_suburban | 5704 | 32284 | -26580 | -17.2562 [-17.4862, -17.0101] |
| real_gain | practical_low_suburban | 9012 | 25246 | -16234 | -10.5394 [-10.7718, -10.3102] |
| dura_v1 | practical_low_suburban | 7002 | 36211 | -29209 | -18.9629 [-19.2143, -18.6902] |
| direct | practical_high_urban | 4830 | 26288 | -21458 | -13.9309 [-14.1224, -13.7238] |
| r17 | practical_high_urban | 4458 | 33494 | -29036 | -18.8506 [-19.0968, -18.6286] |
| real_gain | practical_high_urban | 6077 | 24347 | -18270 | -11.8612 [-12.0754, -11.6670] |
| dura_v1 | practical_high_urban | 5022 | 35583 | -30561 | -19.8407 [-20.0817, -19.6057] |
| direct | practical_mid_urban | 9333 | 26686 | -17353 | -11.2658 [-11.5145, -11.0424] |
| r17 | practical_mid_urban | 7678 | 42790 | -35112 | -22.7953 [-23.0796, -22.5271] |
| real_gain | practical_mid_urban | 13720 | 24109 | -10389 | -6.7447 [-6.9831, -6.4939] |
| dura_v1 | practical_mid_urban | 9131 | 46126 | -36995 | -24.0177 [-24.2911, -23.7366] |
| direct | practical_low_urban | 13181 | 25868 | -12687 | -8.2366 [-8.4828, -7.9885] |
| r17 | practical_low_urban | 10435 | 47185 | -36750 | -23.8587 [-24.1530, -23.5815] |
| real_gain | practical_low_urban | 19319 | 23087 | -3768 | -2.4462 [-2.6936, -2.1963] |
| dura_v1 | practical_low_urban | 12591 | 51495 | -38904 | -25.2571 [-25.5577, -24.9585] |
| direct | six_scene | 42664 | 158484 | -115820 | -12.5320 [-12.6828, -12.3937] |
| r17 | six_scene | 37034 | 217027 | -179993 | -19.4757 [-19.6341, -19.3126] |
| real_gain | six_scene | 59226 | 145660 | -86434 | -9.3524 [-9.4976, -9.2152] |
| dura_v1 | six_scene | 43518 | 235777 | -192259 | -20.8029 [-20.9697, -20.6328] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | 8-8 | practical_high | 22263 | 93 | 4521 | -19.8895 |
| by_receiver | r17 | 8-8 | practical_low_urban | 22263 | 651 | 7876 | -32.4529 |
| by_receiver | real_gain | 8-8 | practical_high | 22263 | 93 | 4395 | -19.3235 |
| by_receiver | dura_v1 | 8-8 | practical_low_urban | 22263 | 691 | 8548 | -35.2917 |
| by_transmitter | direct | 1 | practical_high | 25977 | 41 | 13389 | -51.3839 |
| by_transmitter | r17 | 1 | practical_high | 25977 | 207 | 12613 | -47.7576 |
| by_transmitter | real_gain | 1 | practical_high | 25977 | 46 | 11579 | -44.3970 |
| by_transmitter | dura_v1 | 1 | practical_high | 25977 | 232 | 13448 | -50.8758 |
| by_day | direct | 2021_03_08 | practical_high | 37044 | 637 | 6334 | -15.3790 |
| by_day | r17 | 2021_03_08 | practical_low_urban | 37044 | 1917 | 11370 | -25.5183 |
| by_day | real_gain | 2021_03_08 | practical_high | 37044 | 754 | 5838 | -13.7242 |
| by_day | dura_v1 | 2021_03_08 | practical_low_urban | 37044 | 2356 | 12441 | -27.2244 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

