# 双数据集正式测试结果

独立评分后的已冻结预测；百分比差及置信区间单位为百分点。
六景均值对六个 practical 场景等权；其改对、改错为六景包-场景次数之和。
配对区间按接收机分层重采样物理包，并在各视图中共享抽样。

分组文件的 LoRa 发射机标签索引 0 至 9 对应实际发射机 31 至 40；WiSig 发射机标签索引 0 至 5 依次对应 TX 14-10、14-7、20-15、20-19、6-15、8-20。TX 与同名接收机是不同分组。

[完整逐场景准确率](overall.csv) · [各对照配对结果](paired.csv) · [逐接收机、发射机和日期结果](groups.csv)

## 方法、训练和成本

两数据集共享粗恢复、信道作用估计、三个展开先验、相位对齐逐频实增益与逐包松弛 MAP 求解；LoRa 为 8192 点，WiSig 为 256 点，分别从随机初始化训练全部恢复参数。

LoRa 和 WiSig 从随机初始化独立训练相同结构。LoRa 使用原生实增益教师；WiSig 使用目标访问前由源验证规则选择的 R17 波形教师，DURA v1 仅作为冻结评测对照。原使用 DURA v1 教师的 WiSig 行因来源资格未核实而保留但不用于本版。逐频实增益作用于相位对齐的接收与展开恢复差值，直流修正为零；LoRa 为 8 个 1024 点块，WiSig 为 1 个 256 点块。

合法源 U 通用扰动／clean 同包训练；冻结识别器与各数据集原恢复教师共同指导，教师只在训练时使用。clean 识别器置信度至少 0.95 时生成伪标签；分类间隔约束仅用于恢复教师与伪标签一致的包。损失包含 clean 与恢复教师识别 KL、伪标签交叉熵、波形教师拟合、分类间隔及 clean 保持。未使用 U 真 TX、源 V 或目标信息训练或选择权重。

| 数据集 | 识别教师 | 恢复教师 | 步数 | Batch | 训练秒数 | 峰值 CUDA 字节 | 恢复参数 | 伪标签接受 / 曝光 | 间隔接受 / 曝光 | B1 时延 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| lora | LoRa W24 E104 | LoRa native real gain | 10000 | 2 | 9380.33 | 2204830208 | 4676467 | 18472 / 20000 | 11276 / 20000 | 148.343 ms |
| wisig | WiSig Tri-SIG-TIME SSL F0 default head | WiSig source-selected R17 | 10000 | 16 | 8523.95 | 648487424 | 4676467 | 146671 / 160000 | 84324 / 160000 | 122.917 ms |

权重：LoRa `runs/20261130-phase1-shared-innovation-s2026112979-r01/lora/model.pt`；WiSig `runs/20261130-phase1-shared-innovation-wisig-r17-s2026112979-r02/wisig/model.pt`。训练耗时不含两类教师的历史训练成本。

教师来源、已有标签和伪标签知识及可核实的历史预算见 `docs/goals/SHARED_FUSION_TEACHER_LINEAGE_20261130.md`；未核全的上游耗时保持未知。

目标历史 Full、此前筛查和正式成绩在定义本候选前已曝光；完整样本和排除本任务部分开发包另列，均须结合该曝光背景解读。时延为共享 GPU 上同步批量 1 恢复加默认头，含输入转换及输出回传，不含 checkpoint 载入与信道生成。


## lora

数据曝光：Historical Full and this task's b200_2 positions 0..1199 were exposed.

范围说明：LoRa original fixed DURA v1 checkpoint under LoRa contract unavailable

### all_registered（30000 个物理包）

| 视图 | direct | r17 | real_gain | lora_r69_adapt | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 95.2200% | 95.1433% | 95.5467% | 95.2200% | 94.6767% |
| practical_high | 90.0633% | 54.6667% | 92.9000% | 90.0800% | 89.1400% |
| practical_mid | 82.7700% | 42.9900% | 89.0100% | 82.8167% | 82.4700% |
| practical_low_suburban | 75.6400% | 37.5767% | 84.8667% | 75.6200% | 76.2700% |
| practical_high_urban | 85.7467% | 52.4233% | 89.7733% | 85.7867% | 85.1467% |
| practical_mid_urban | 63.7733% | 35.5533% | 75.1133% | 63.9400% | 64.7100% |
| practical_low_urban | 47.7167% | 27.6400% | 62.1167% | 47.9167% | 49.0033% |
| six_scene | 74.2850% | 41.8083% | 82.2967% | 74.3600% | 74.4567% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 74.4567% | 82.2967% | -7.8400 | 否 |
| practical_low_urban | 49.0033% | 62.1167% | -13.1133 | 否 |
| clean | 94.6767% | 95.5467% | -0.8700 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 277 | 440 | -163 | -0.5433 [-0.7067, -0.3799] |
| r17 | clean | 314 | 454 | -140 | -0.4667 [-0.6400, -0.3000] |
| real_gain | clean | 218 | 479 | -261 | -0.8700 [-1.0301, -0.6999] |
| lora_r69_adapt | clean | 277 | 440 | -163 | -0.5433 [-0.7067, -0.3799] |
| direct | practical_high | 893 | 1170 | -277 | -0.9233 [-1.2268, -0.6133] |
| r17 | practical_high | 11318 | 976 | +10342 | +34.4733 [+33.8963, +35.1103] |
| real_gain | practical_high | 641 | 1769 | -1128 | -3.7600 [-4.0868, -3.4367] |
| lora_r69_adapt | practical_high | 891 | 1173 | -282 | -0.9400 [-1.2467, -0.6333] |
| direct | practical_mid | 1265 | 1355 | -90 | -0.3000 [-0.6268, +0.0334] |
| r17 | practical_mid | 13336 | 1492 | +11844 | +39.4800 [+38.8098, +40.1436] |
| real_gain | practical_mid | 930 | 2892 | -1962 | -6.5400 [-6.9467, -6.1433] |
| lora_r69_adapt | practical_mid | 1270 | 1374 | -104 | -0.3467 [-0.6701, -0.0163] |
| direct | practical_low_suburban | 1678 | 1489 | +189 | +0.6300 [+0.2800, +1.0134] |
| r17 | practical_low_suburban | 13625 | 2017 | +11608 | +38.6933 [+37.9967, +39.3834] |
| real_gain | practical_low_suburban | 1272 | 3851 | -2579 | -8.5967 [-9.0367, -8.1699] |
| lora_r69_adapt | practical_low_suburban | 1701 | 1506 | +195 | +0.6500 [+0.2866, +1.0233] |
| direct | practical_high_urban | 1028 | 1208 | -180 | -0.6000 [-0.9000, -0.2700] |
| r17 | practical_high_urban | 11036 | 1219 | +9817 | +32.7233 [+32.0897, +33.3307] |
| real_gain | practical_high_urban | 831 | 2219 | -1388 | -4.6267 [-4.9667, -4.2800] |
| lora_r69_adapt | practical_high_urban | 1045 | 1237 | -192 | -0.6400 [-0.9301, -0.3133] |
| direct | practical_mid_urban | 1904 | 1623 | +281 | +0.9367 [+0.5700, +1.3167] |
| r17 | practical_mid_urban | 11100 | 2353 | +8747 | +29.1567 [+28.4967, +29.8569] |
| real_gain | practical_mid_urban | 1731 | 4852 | -3121 | -10.4033 [-10.8800, -9.8998] |
| lora_r69_adapt | practical_mid_urban | 1975 | 1744 | +231 | +0.7700 [+0.3999, +1.1501] |
| direct | practical_low_urban | 2307 | 1921 | +386 | +1.2867 [+0.8433, +1.6767] |
| r17 | practical_low_urban | 9412 | 3003 | +6409 | +21.3633 [+20.6966, +22.0735] |
| real_gain | practical_low_urban | 2297 | 6231 | -3934 | -13.1133 [-13.6835, -12.5033] |
| lora_r69_adapt | practical_low_urban | 2403 | 2077 | +326 | +1.0867 [+0.6400, +1.4900] |
| direct | six_scene | 9075 | 8766 | +309 | +0.1717 [+0.0127, +0.3311] |
| r17 | six_scene | 69827 | 11060 | +58767 | +32.6483 [+32.3021, +33.0056] |
| real_gain | six_scene | 7702 | 21814 | -14112 | -7.8400 [-8.0428, -7.6265] |
| lora_r69_adapt | six_scene | 9285 | 9111 | +174 | +0.0967 [-0.0650, +0.2556] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | b210_2 | practical_high | 2000 | 43 | 123 | -4.0000 |
| by_receiver | r17 | rtl_6 | clean | 2000 | 6 | 62 | -2.8000 |
| by_receiver | real_gain | b210_2 | practical_low_urban | 2000 | 155 | 462 | -15.3500 |
| by_receiver | lora_r69_adapt | b210_2 | practical_high | 2000 | 43 | 123 | -4.0000 |
| by_transmitter | direct | 8 | practical_mid_urban | 3000 | 59 | 420 | -12.0333 |
| by_transmitter | r17 | 7 | clean | 3000 | 11 | 210 | -6.6333 |
| by_transmitter | real_gain | 8 | practical_low_urban | 3000 | 85 | 1131 | -34.8667 |
| by_transmitter | lora_r69_adapt | 8 | practical_mid_urban | 3000 | 48 | 509 | -15.3667 |
| by_day | direct | date_unavailable | practical_high | 30000 | 893 | 1170 | -0.9233 |
| by_day | r17 | date_unavailable | clean | 30000 | 314 | 454 | -0.4667 |
| by_day | real_gain | date_unavailable | practical_low_urban | 30000 | 2297 | 6231 | -13.1133 |
| by_day | lora_r69_adapt | date_unavailable | practical_high | 30000 | 891 | 1173 | -0.9400 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

### development_excluded（28800 个物理包）

| 视图 | direct | r17 | real_gain | lora_r69_adapt | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 95.0208% | 94.9410% | 95.3611% | 95.0208% | 94.4653% |
| practical_high | 89.8611% | 54.6007% | 92.6979% | 89.8750% | 89.0069% |
| practical_mid | 82.7083% | 43.0729% | 88.8542% | 82.7535% | 82.4792% |
| practical_low_suburban | 75.6042% | 37.7361% | 84.8160% | 75.5799% | 76.3368% |
| practical_high_urban | 85.6215% | 52.4444% | 89.6007% | 85.6667% | 85.1215% |
| practical_mid_urban | 63.7812% | 35.5903% | 75.1389% | 63.9340% | 64.7222% |
| practical_low_urban | 47.7500% | 27.7465% | 62.1944% | 47.9236% | 49.1007% |
| six_scene | 74.2211% | 41.8652% | 82.2170% | 74.2888% | 74.4612% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 74.4612% | 82.2170% | -7.7558 | 否 |
| practical_low_urban | 49.1007% | 62.1944% | -13.0938 | 否 |
| clean | 94.4653% | 95.3611% | -0.8958 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 277 | 437 | -160 | -0.5556 [-0.7361, -0.3750] |
| r17 | clean | 314 | 451 | -137 | -0.4757 [-0.6737, -0.2882] |
| real_gain | clean | 218 | 476 | -258 | -0.8958 [-1.0764, -0.7188] |
| lora_r69_adapt | clean | 277 | 437 | -160 | -0.5556 [-0.7361, -0.3750] |
| direct | practical_high | 862 | 1108 | -246 | -0.8542 [-1.1354, -0.5521] |
| r17 | practical_high | 10848 | 939 | +9909 | +34.4062 [+33.8055, +34.9965] |
| real_gain | practical_high | 628 | 1691 | -1063 | -3.6910 [-4.0000, -3.3506] |
| lora_r69_adapt | practical_high | 861 | 1111 | -250 | -0.8681 [-1.1530, -0.5660] |
| direct | practical_mid | 1207 | 1273 | -66 | -0.2292 [-0.5487, +0.1216] |
| r17 | practical_mid | 12770 | 1421 | +11349 | +39.4062 [+38.7635, +40.0452] |
| real_gain | practical_mid | 909 | 2745 | -1836 | -6.3750 [-6.7813, -5.9685] |
| lora_r69_adapt | practical_mid | 1212 | 1291 | -79 | -0.2743 [-0.5972, +0.0660] |
| direct | practical_low_suburban | 1624 | 1413 | +211 | +0.7326 [+0.3610, +1.1251] |
| r17 | practical_low_suburban | 13048 | 1931 | +11117 | +38.6007 [+37.8576, +39.2674] |
| real_gain | practical_low_suburban | 1233 | 3675 | -2442 | -8.4792 [-8.9618, -8.0000] |
| lora_r69_adapt | practical_low_suburban | 1647 | 1429 | +218 | +0.7569 [+0.3610, +1.1633] |
| direct | practical_high_urban | 990 | 1134 | -144 | -0.5000 [-0.8160, -0.1874] |
| r17 | practical_high_urban | 10567 | 1156 | +9411 | +32.6771 [+32.0553, +33.2678] |
| real_gain | practical_high_urban | 809 | 2099 | -1290 | -4.4792 [-4.8300, -4.1389] |
| lora_r69_adapt | practical_high_urban | 1005 | 1162 | -157 | -0.5451 [-0.8577, -0.2188] |
| direct | practical_mid_urban | 1810 | 1539 | +271 | +0.9410 [+0.5556, +1.3231] |
| r17 | practical_mid_urban | 10635 | 2245 | +8390 | +29.1319 [+28.3777, +29.7573] |
| real_gain | practical_mid_urban | 1652 | 4652 | -3000 | -10.4167 [-10.9134, -9.8854] |
| lora_r69_adapt | practical_mid_urban | 1882 | 1655 | +227 | +0.7882 [+0.3957, +1.1875] |
| direct | practical_low_urban | 2224 | 1835 | +389 | +1.3507 [+0.9339, +1.7812] |
| r17 | practical_low_urban | 9034 | 2884 | +6150 | +21.3542 [+20.6354, +22.0696] |
| real_gain | practical_low_urban | 2215 | 5986 | -3771 | -13.0938 [-13.6841, -12.5208] |
| lora_r69_adapt | practical_low_urban | 2322 | 1983 | +339 | +1.1771 [+0.7430, +1.6076] |
| direct | six_scene | 8717 | 8302 | +415 | +0.2402 [+0.0654, +0.3947] |
| r17 | six_scene | 66902 | 10576 | +56326 | +32.5961 [+32.2354, +32.9213] |
| real_gain | six_scene | 7446 | 20848 | -13402 | -7.7558 [-7.9914, -7.5427] |
| lora_r69_adapt | six_scene | 8929 | 8631 | +298 | +0.1725 [-0.0018, +0.3351] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | b210_2 | practical_high | 2000 | 43 | 123 | -4.0000 |
| by_receiver | r17 | rtl_6 | clean | 2000 | 6 | 62 | -2.8000 |
| by_receiver | real_gain | b210_2 | practical_low_urban | 2000 | 155 | 462 | -15.3500 |
| by_receiver | lora_r69_adapt | b210_2 | practical_high | 2000 | 43 | 123 | -4.0000 |
| by_transmitter | direct | 8 | practical_mid_urban | 2866 | 56 | 391 | -11.6888 |
| by_transmitter | r17 | 7 | clean | 2874 | 11 | 209 | -6.8894 |
| by_transmitter | real_gain | 8 | practical_low_urban | 2866 | 83 | 1071 | -34.4731 |
| by_transmitter | lora_r69_adapt | 8 | practical_mid_urban | 2866 | 46 | 476 | -15.0035 |
| by_day | direct | date_unavailable | practical_high | 28800 | 862 | 1108 | -0.8542 |
| by_day | r17 | date_unavailable | clean | 28800 | 314 | 451 | -0.4757 |
| by_day | real_gain | date_unavailable | practical_low_urban | 28800 | 2215 | 5986 | -13.0938 |
| by_day | lora_r69_adapt | date_unavailable | practical_high | 28800 | 861 | 1111 | -0.8681 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

## wisig

数据曝光：Historical Main and truth were exposed; prior shared pilot physical IDs are excluded in the subset.

### all_registered（168000 个物理包）

| 视图 | direct | r17 | real_gain | dura_v1 | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 86.5387% | 86.3905% | 85.1988% | 86.6155% | 86.1411% |
| practical_high | 80.6161% | 83.4030% | 79.0804% | 84.3446% | 81.1125% |
| practical_mid | 78.1119% | 81.4048% | 75.9238% | 83.0173% | 78.2488% |
| practical_low_suburban | 75.7440% | 79.5988% | 72.7863% | 81.3196% | 75.7315% |
| practical_high_urban | 77.0548% | 82.0869% | 74.9685% | 83.0494% | 76.9494% |
| practical_mid_urban | 62.8113% | 74.4940% | 58.2768% | 75.7208% | 60.8268% |
| practical_low_urban | 51.5827% | 67.3821% | 45.7012% | 68.8089% | 49.4780% |
| six_scene | 70.9868% | 78.0616% | 67.7895% | 79.3768% | 70.3912% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 70.3912% | 79.3768% | -8.9856 | 否 |
| practical_low_urban | 49.4780% | 68.8089% | -19.3310 | 否 |
| clean | 86.1411% | 86.6155% | -0.4744 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 3200 | 3868 | -668 | -0.3976 [-0.4863, -0.3024] |
| r17 | clean | 3177 | 3596 | -419 | -0.2494 [-0.3441, -0.1589] |
| real_gain | clean | 4703 | 3120 | +1583 | +0.9423 [+0.8434, +1.0447] |
| dura_v1 | clean | 3213 | 4010 | -797 | -0.4744 [-0.5679, -0.3815] |
| direct | practical_high | 4776 | 3942 | +834 | +0.4964 [+0.3946, +0.6036] |
| r17 | practical_high | 8717 | 12565 | -3848 | -2.2905 [-2.4507, -2.1166] |
| real_gain | practical_high | 6770 | 3356 | +3414 | +2.0321 [+1.9226, +2.1470] |
| dura_v1 | practical_high | 8643 | 14073 | -5430 | -3.2321 [-3.4000, -3.0613] |
| direct | practical_mid | 5591 | 5361 | +230 | +0.1369 [+0.0107, +0.2721] |
| r17 | practical_mid | 10069 | 15371 | -5302 | -3.1560 [-3.3453, -2.9678] |
| real_gain | practical_mid | 8672 | 4766 | +3906 | +2.3250 [+2.1863, +2.4548] |
| dura_v1 | practical_mid | 9616 | 17627 | -8011 | -4.7685 [-4.9697, -4.5714] |
| direct | practical_low_suburban | 6570 | 6591 | -21 | -0.0125 [-0.1471, +0.1221] |
| r17 | practical_low_suburban | 11118 | 17615 | -6497 | -3.8673 [-4.0726, -3.6839] |
| real_gain | practical_low_suburban | 11043 | 6095 | +4948 | +2.9452 [+2.7922, +3.1024] |
| dura_v1 | practical_low_suburban | 10910 | 20298 | -9388 | -5.5881 [-5.8083, -5.3988] |
| direct | practical_high_urban | 5994 | 6171 | -177 | -0.1054 [-0.2363, +0.0167] |
| r17 | practical_high_urban | 9019 | 17650 | -8631 | -5.1375 [-5.3345, -4.9506] |
| real_gain | practical_high_urban | 8633 | 5305 | +3328 | +1.9810 [+1.8446, +2.1191] |
| dura_v1 | practical_high_urban | 9200 | 19448 | -10248 | -6.1000 [-6.3084, -5.9112] |
| direct | practical_mid_urban | 10577 | 13911 | -3334 | -1.9845 [-2.1744, -1.8107] |
| r17 | practical_mid_urban | 12143 | 35104 | -22961 | -13.6673 [-13.9185, -13.4302] |
| real_gain | practical_mid_urban | 16071 | 11787 | +4284 | +2.5500 [+2.3624, +2.7383] |
| dura_v1 | practical_mid_urban | 13063 | 38085 | -25022 | -14.8940 [-15.1429, -14.6565] |
| direct | practical_low_urban | 14411 | 17947 | -3536 | -2.1048 [-2.3084, -1.8964] |
| r17 | practical_low_urban | 14503 | 44582 | -30079 | -17.9042 [-18.1697, -17.6470] |
| real_gain | practical_low_urban | 21674 | 15329 | +6345 | +3.7768 [+3.5446, +4.0036] |
| dura_v1 | practical_low_urban | 15751 | 48227 | -32476 | -19.3310 [-19.6084, -19.0619] |
| direct | six_scene | 47919 | 53923 | -6004 | -0.5956 [-0.6676, -0.5283] |
| r17 | six_scene | 65569 | 142887 | -77318 | -7.6704 [-7.7931, -7.5576] |
| real_gain | six_scene | 72863 | 46638 | +26225 | +2.6017 [+2.5264, +2.6742] |
| dura_v1 | six_scene | 67183 | 157758 | -90575 | -8.9856 [-9.1200, -8.8662] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | 2-1 | practical_low_urban | 24000 | 1860 | 2660 | -3.3333 |
| by_receiver | r17 | 8-8 | practical_low_urban | 24000 | 1213 | 6768 | -23.1458 |
| by_receiver | real_gain | 2-1 | clean | 24000 | 189 | 484 | -1.2292 |
| by_receiver | dura_v1 | 8-8 | practical_low_urban | 24000 | 1088 | 7345 | -26.0708 |
| by_transmitter | direct | 1 | clean | 28000 | 341 | 2800 | -8.7821 |
| by_transmitter | r17 | 4 | practical_low_urban | 28000 | 262 | 12077 | -42.1964 |
| by_transmitter | real_gain | 2 | practical_low_urban | 28000 | 2857 | 4386 | -5.4607 |
| by_transmitter | dura_v1 | 4 | practical_low_urban | 28000 | 221 | 12269 | -43.0286 |
| by_day | direct | 2021_03_08 | practical_low_urban | 42000 | 3290 | 4521 | -2.9310 |
| by_day | r17 | 2021_03_08 | practical_low_urban | 42000 | 2925 | 11182 | -19.6595 |
| by_day | real_gain | 2021_03_08 | clean | 42000 | 931 | 852 | +0.1881 |
| by_day | dura_v1 | 2021_03_08 | practical_low_urban | 42000 | 3088 | 12112 | -21.4857 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

### development_excluded（154032 个物理包）

| 视图 | direct | r17 | real_gain | dura_v1 | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 86.2470% | 86.0912% | 84.8999% | 86.3223% | 85.8822% |
| practical_high | 80.4242% | 83.0821% | 78.8641% | 84.0585% | 80.8994% |
| practical_mid | 77.9007% | 81.0708% | 75.7180% | 82.7400% | 78.0137% |
| practical_low_suburban | 75.5376% | 79.3004% | 72.5836% | 81.0072% | 75.5246% |
| practical_high_urban | 76.8542% | 81.7739% | 74.7845% | 82.7640% | 76.7392% |
| practical_mid_urban | 62.6766% | 74.2060% | 58.1554% | 75.4285% | 60.8075% |
| practical_low_urban | 51.5179% | 67.1399% | 45.7275% | 68.5384% | 49.4858% |
| six_scene | 70.8185% | 77.7622% | 67.6389% | 79.0894% | 70.2450% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 70.2450% | 79.0894% | -8.8444 | 否 |
| practical_low_urban | 49.4858% | 68.5384% | -19.0525 | 否 |
| clean | 85.8822% | 86.3223% | -0.4402 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 3006 | 3568 | -562 | -0.3649 [-0.4720, -0.2616] |
| r17 | clean | 2988 | 3310 | -322 | -0.2090 [-0.3123, -0.1097] |
| real_gain | clean | 4382 | 2869 | +1513 | +0.9823 [+0.8712, +1.0907] |
| dura_v1 | clean | 3019 | 3697 | -678 | -0.4402 [-0.5512, -0.3363] |
| direct | practical_high | 4386 | 3654 | +732 | +0.4752 [+0.3532, +0.5882] |
| r17 | practical_high | 8175 | 11537 | -3362 | -2.1827 [-2.3554, -2.0165] |
| real_gain | practical_high | 6247 | 3112 | +3135 | +2.0353 [+1.9035, +2.1548] |
| dura_v1 | practical_high | 8082 | 12948 | -4866 | -3.1591 [-3.3389, -2.9682] |
| direct | practical_mid | 5116 | 4942 | +174 | +0.1130 [-0.0091, +0.2402] |
| r17 | practical_mid | 9411 | 14120 | -4709 | -3.0572 [-3.2566, -2.8468] |
| real_gain | practical_mid | 7945 | 4409 | +3536 | +2.2956 [+2.1534, +2.4281] |
| dura_v1 | practical_mid | 8957 | 16237 | -7280 | -4.7263 [-4.9257, -4.5185] |
| direct | practical_low_suburban | 6060 | 6080 | -20 | -0.0130 [-0.1474, +0.1415] |
| r17 | practical_low_suburban | 10366 | 16182 | -5816 | -3.7758 [-3.9876, -3.5648] |
| real_gain | practical_low_suburban | 10143 | 5613 | +4530 | +2.9409 [+2.7812, +3.1104] |
| dura_v1 | practical_low_suburban | 10182 | 18627 | -8445 | -5.4826 [-5.7001, -5.2567] |
| direct | practical_high_urban | 5500 | 5677 | -177 | -0.1149 [-0.2467, +0.0110] |
| r17 | practical_high_urban | 8426 | 16181 | -7755 | -5.0347 [-5.2158, -4.8308] |
| real_gain | practical_high_urban | 7934 | 4923 | +3011 | +1.9548 [+1.8055, +2.1087] |
| dura_v1 | practical_high_urban | 8545 | 17825 | -9280 | -6.0247 [-6.2227, -5.8079] |
| direct | practical_mid_urban | 9774 | 12653 | -2879 | -1.8691 [-2.0569, -1.6697] |
| r17 | practical_mid_urban | 11329 | 31967 | -20638 | -13.3985 [-13.6518, -13.1283] |
| real_gain | practical_mid_urban | 14875 | 10790 | +4085 | +2.6520 [+2.4462, +2.8559] |
| dura_v1 | practical_mid_urban | 12196 | 34717 | -22521 | -14.6210 [-14.8813, -14.3587] |
| direct | practical_low_urban | 13257 | 16387 | -3130 | -2.0320 [-2.2464, -1.8178] |
| r17 | practical_low_urban | 13480 | 40673 | -27193 | -17.6541 [-17.9404, -17.3918] |
| real_gain | practical_low_urban | 19895 | 14106 | +5789 | +3.7583 [+3.5167, +3.9915] |
| dura_v1 | practical_low_urban | 14635 | 43982 | -29347 | -19.0525 [-19.3544, -18.7609] |
| direct | six_scene | 44093 | 49393 | -5300 | -0.5735 [-0.6510, -0.4984] |
| r17 | six_scene | 61187 | 130660 | -69473 | -7.5172 [-7.6379, -7.3952] |
| real_gain | six_scene | 67039 | 42953 | +24086 | +2.6062 [+2.5192, +2.6860] |
| dura_v1 | six_scene | 62597 | 144336 | -81739 | -8.8444 [-8.9670, -8.7051] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | 2-1 | practical_low_urban | 22268 | 1737 | 2474 | -3.3097 |
| by_receiver | r17 | 8-8 | practical_low_urban | 22263 | 1123 | 6270 | -23.1191 |
| by_receiver | real_gain | 7-14 | clean | 22260 | 399 | 680 | -1.2624 |
| by_receiver | dura_v1 | 8-8 | practical_low_urban | 22263 | 1012 | 6791 | -25.9579 |
| by_transmitter | direct | 1 | clean | 25977 | 317 | 2590 | -8.7500 |
| by_transmitter | r17 | 4 | practical_low_urban | 25972 | 236 | 11220 | -42.2917 |
| by_transmitter | real_gain | 2 | practical_low_urban | 25972 | 2622 | 4065 | -5.5560 |
| by_transmitter | dura_v1 | 4 | practical_low_urban | 25972 | 198 | 11392 | -43.1003 |
| by_day | direct | 2021_03_08 | practical_low_urban | 37044 | 2935 | 3928 | -2.6806 |
| by_day | r17 | 2021_03_08 | practical_low_urban | 37044 | 2644 | 9758 | -19.2042 |
| by_day | real_gain | 2021_03_08 | clean | 37044 | 842 | 760 | +0.2214 |
| by_day | dura_v1 | 2021_03_08 | practical_low_urban | 37044 | 2792 | 10538 | -20.9103 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

