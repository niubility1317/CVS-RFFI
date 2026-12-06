# 双数据集正式测试结果

独立评分后的已冻结预测；百分比差及置信区间单位为百分点。
六景均值对六个 practical 场景等权；其改对、改错为六景包-场景次数之和。
配对区间按接收机分层重采样物理包，并在各视图中共享抽样。

分组文件的 LoRa 发射机标签索引 0 至 9 对应实际发射机 31 至 40；WiSig 发射机标签索引 0 至 5 依次对应 TX 14-10、14-7、20-15、20-19、6-15、8-20。TX 与同名接收机是不同分组。

[完整逐场景准确率](overall.csv) · [各对照配对结果](paired.csv) · [逐接收机、发射机和日期结果](groups.csv)

## 方法、训练和成本

两数据集共享粗恢复、信道作用估计、三个展开先验、相位对齐逐频实增益与逐包松弛 MAP 求解；LoRa 为 8192 点，WiSig 为 256 点，分别从随机初始化训练全部恢复参数。

逐频实增益作用于物理解的频谱；使用扩展的源域训练预算。

合法源 U 通用扰动／clean 同包训练；冻结识别器与各数据集原恢复教师共同指导，教师只在训练时使用。clean 识别器置信度至少 0.95 时生成伪标签；分类间隔约束仅用于恢复教师与伪标签一致的包。损失包含 clean 与恢复教师识别 KL、伪标签交叉熵、波形教师拟合、分类间隔及 clean 保持。未使用 U 真 TX、源 V 或目标信息训练或选择权重。

| 数据集 | 识别教师 | 恢复教师 | 步数 | Batch | 训练秒数 | 峰值 CUDA 字节 | 恢复参数 | 伪标签接受 / 曝光 | 间隔接受 / 曝光 | B1 时延 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| lora | LoRa W24 E104 | LoRa native real gain | 36000 | 4 | 32490.55 | 4244732416 | 4666163 | 132394 / 144000 | 80934 / 144000 | 128.572 ms |
| wisig | WiSig Tri-SIG-TIME SSL F0 default head | WiSig source-selected R17 | 36000 | 16 | 28857.27 | 645571072 | 4666163 | 527551 / 576000 | 303302 / 576000 | 112.131 ms |

权重：LoRa `runs/20261130-phase1-shared-extended-fresh-train-s2026113019-r01/lora/model.pt`；WiSig `runs/20261130-phase1-shared-extended-fresh-train-s2026113019-r01/wisig/model.pt`。训练耗时不含两类教师的历史训练成本。

教师来源、已有标签和伪标签知识及可核实的历史预算见 `docs/goals/SHARED_FUSION_TEACHER_LINEAGE_20261130.md`；未核全的上游耗时保持未知。

目标历史 Full、此前筛查和正式成绩在定义本候选前已曝光；完整样本和排除本任务部分开发包另列，均须结合该曝光背景解读。时延为共享 GPU 上同步批量 1 恢复加默认头，含输入转换及输出回传，不含 checkpoint 载入与信道生成。


## lora

数据曝光：Historical Full and this task's b200_2 positions 0..1199 were exposed.

范围说明：LoRa original fixed DURA v1 checkpoint under LoRa contract unavailable

### all_registered（30000 个物理包）

| 视图 | direct | r17 | real_gain | lora_r69_adapt | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 95.2200% | 95.1433% | 95.5467% | 95.2200% | 95.2067% |
| practical_high | 90.0633% | 54.6667% | 92.9000% | 90.0800% | 62.9233% |
| practical_mid | 82.7700% | 42.9900% | 89.0100% | 82.8167% | 59.7067% |
| practical_low_suburban | 75.6400% | 37.5767% | 84.8667% | 75.6200% | 56.3800% |
| practical_high_urban | 85.7467% | 52.4233% | 89.7733% | 85.7867% | 60.6500% |
| practical_mid_urban | 63.7733% | 35.5533% | 75.1133% | 63.9400% | 49.7500% |
| practical_low_urban | 47.7167% | 27.6400% | 62.1167% | 47.9167% | 40.2533% |
| six_scene | 74.2850% | 41.8083% | 82.2967% | 74.3600% | 54.9439% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 54.9439% | 82.2967% | -27.3528 | 否 |
| practical_low_urban | 40.2533% | 62.1167% | -21.8633 | 否 |
| clean | 95.2067% | 95.5467% | -0.3400 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 364 | 368 | -4 | -0.0133 [-0.1901, +0.1567] |
| r17 | clean | 464 | 445 | +19 | +0.0633 [-0.1367, +0.2633] |
| real_gain | clean | 306 | 408 | -102 | -0.3400 [-0.5233, -0.1699] |
| lora_r69_adapt | clean | 364 | 368 | -4 | -0.0133 [-0.1901, +0.1567] |
| direct | practical_high | 1096 | 9238 | -8142 | -27.1400 [-27.7301, -26.5399] |
| r17 | practical_high | 7119 | 4642 | +2477 | +8.2567 [+7.5133, +8.9638] |
| real_gain | practical_high | 734 | 9727 | -8993 | -29.9767 [-30.5433, -29.4267] |
| lora_r69_adapt | practical_high | 1093 | 9240 | -8147 | -27.1567 [-27.7467, -26.5500] |
| direct | practical_mid | 1729 | 8648 | -6919 | -23.0633 [-23.6472, -22.4565] |
| r17 | practical_mid | 9422 | 4407 | +5015 | +16.7167 [+15.9599, +17.4370] |
| real_gain | practical_mid | 1034 | 9825 | -8791 | -29.3033 [-29.9168, -28.6799] |
| lora_r69_adapt | practical_mid | 1732 | 8665 | -6933 | -23.1100 [-23.7067, -22.4765] |
| direct | practical_low_suburban | 2216 | 7994 | -5778 | -19.2600 [-19.9501, -18.6433] |
| r17 | practical_low_suburban | 9959 | 4318 | +5641 | +18.8033 [+18.0299, +19.6034] |
| real_gain | practical_low_suburban | 1217 | 9763 | -8546 | -28.4867 [-29.1101, -27.8564] |
| lora_r69_adapt | practical_low_suburban | 2227 | 7999 | -5772 | -19.2400 [-19.9102, -18.6032] |
| direct | practical_high_urban | 1394 | 8923 | -7529 | -25.0967 [-25.6933, -24.5299] |
| r17 | practical_high_urban | 7085 | 4617 | +2468 | +8.2267 [+7.4167, +8.8602] |
| real_gain | practical_high_urban | 953 | 9690 | -8737 | -29.1233 [-29.7467, -28.5099] |
| lora_r69_adapt | practical_high_urban | 1398 | 8939 | -7541 | -25.1367 [-25.7333, -24.5733] |
| direct | practical_mid_urban | 2848 | 7055 | -4207 | -14.0233 [-14.7233, -13.4033] |
| r17 | practical_mid_urban | 8444 | 4185 | +4259 | +14.1967 [+13.5033, +14.9235] |
| real_gain | practical_mid_urban | 1764 | 9373 | -7609 | -25.3633 [-25.9633, -24.7531] |
| lora_r69_adapt | practical_mid_urban | 2846 | 7103 | -4257 | -14.1900 [-14.8537, -13.5930] |
| direct | practical_low_urban | 3430 | 5669 | -2239 | -7.4633 [-8.0734, -6.8666] |
| r17 | practical_low_urban | 7836 | 4052 | +3784 | +12.6133 [+11.9598, +13.3302] |
| real_gain | practical_low_urban | 2283 | 8842 | -6559 | -21.8633 [-22.4835, -21.2266] |
| lora_r69_adapt | practical_low_urban | 3432 | 5731 | -2299 | -7.6633 [-8.2767, -7.0333] |
| direct | six_scene | 12713 | 47527 | -34814 | -19.3411 [-19.6739, -19.0283] |
| r17 | six_scene | 49865 | 26221 | +23644 | +13.1356 [+12.7066, +13.5318] |
| real_gain | six_scene | 7985 | 57220 | -49235 | -27.3528 [-27.6668, -27.0666] |
| lora_r69_adapt | six_scene | 12728 | 47677 | -34949 | -19.4161 [-19.7495, -19.1033] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | b200_2 | practical_high | 2000 | 43 | 739 | -34.8000 |
| by_receiver | r17 | n210_1 | clean | 2000 | 3 | 44 | -2.0500 |
| by_receiver | real_gain | b200_2 | practical_high | 2000 | 9 | 774 | -38.2500 |
| by_receiver | lora_r69_adapt | b200_2 | practical_high | 2000 | 42 | 739 | -34.8500 |
| by_transmitter | direct | 1 | practical_high | 3000 | 108 | 1521 | -47.1000 |
| by_transmitter | r17 | 5 | practical_high | 3000 | 167 | 1127 | -32.0000 |
| by_transmitter | real_gain | 1 | practical_high | 3000 | 69 | 1591 | -50.7333 |
| by_transmitter | lora_r69_adapt | 1 | practical_high | 3000 | 108 | 1521 | -47.1000 |
| by_day | direct | date_unavailable | practical_high | 30000 | 1096 | 9238 | -27.1400 |
| by_day | r17 | date_unavailable | clean | 30000 | 464 | 445 | +0.0633 |
| by_day | real_gain | date_unavailable | practical_high | 30000 | 734 | 9727 | -29.9767 |
| by_day | lora_r69_adapt | date_unavailable | practical_high | 30000 | 1093 | 9240 | -27.1567 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

### development_excluded（28800 个物理包）

| 视图 | direct | r17 | real_gain | lora_r69_adapt | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 95.0208% | 94.9410% | 95.3611% | 95.0208% | 95.0174% |
| practical_high | 89.8611% | 54.6007% | 92.6979% | 89.8750% | 63.0312% |
| practical_mid | 82.7083% | 43.0729% | 88.8542% | 82.7535% | 59.8854% |
| practical_low_suburban | 75.6042% | 37.7361% | 84.8160% | 75.5799% | 56.4896% |
| practical_high_urban | 85.6215% | 52.4444% | 89.6007% | 85.6667% | 60.8160% |
| practical_mid_urban | 63.7812% | 35.5903% | 75.1389% | 63.9340% | 49.9271% |
| practical_low_urban | 47.7500% | 27.7465% | 62.1944% | 47.9236% | 40.3646% |
| six_scene | 74.2211% | 41.8652% | 82.2170% | 74.2888% | 55.0856% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 55.0856% | 82.2170% | -27.1314 | 否 |
| practical_low_urban | 40.3646% | 62.1944% | -21.8299 | 否 |
| clean | 95.0174% | 95.3611% | -0.3438 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 364 | 365 | -1 | -0.0035 [-0.1841, +0.1772] |
| r17 | clean | 464 | 442 | +22 | +0.0764 [-0.1354, +0.2812] |
| real_gain | clean | 306 | 405 | -99 | -0.3438 [-0.5139, -0.1632] |
| lora_r69_adapt | clean | 364 | 365 | -1 | -0.0035 [-0.1841, +0.1772] |
| direct | practical_high | 1075 | 8802 | -7727 | -26.8299 [-27.4239, -26.2396] |
| r17 | practical_high | 6842 | 4414 | +2428 | +8.4306 [+7.7396, +9.1286] |
| real_gain | practical_high | 728 | 9272 | -8544 | -29.6667 [-30.2364, -29.1006] |
| lora_r69_adapt | practical_high | 1073 | 8804 | -7731 | -26.8438 [-27.4480, -26.2636] |
| direct | practical_mid | 1663 | 8236 | -6573 | -22.8229 [-23.4167, -22.1836] |
| r17 | practical_mid | 9036 | 4194 | +4842 | +16.8125 [+16.0691, +17.4654] |
| real_gain | practical_mid | 1008 | 9351 | -8343 | -28.9688 [-29.5837, -28.3542] |
| lora_r69_adapt | practical_mid | 1665 | 8251 | -6586 | -22.8681 [-23.4688, -22.2393] |
| direct | practical_low_suburban | 2135 | 7640 | -5505 | -19.1146 [-19.7679, -18.5139] |
| r17 | practical_low_suburban | 9533 | 4132 | +5401 | +18.7535 [+17.9339, +19.5036] |
| real_gain | practical_low_suburban | 1181 | 9339 | -8158 | -28.3264 [-28.9555, -27.7360] |
| lora_r69_adapt | practical_low_suburban | 2144 | 7642 | -5498 | -19.0903 [-19.7570, -18.4789] |
| direct | practical_high_urban | 1347 | 8491 | -7144 | -24.8056 [-25.4031, -24.2289] |
| r17 | practical_high_urban | 6799 | 4388 | +2411 | +8.3715 [+7.6839, +9.0804] |
| real_gain | practical_high_urban | 930 | 9220 | -8290 | -28.7847 [-29.3993, -28.1907] |
| lora_r69_adapt | practical_high_urban | 1350 | 8507 | -7157 | -24.8507 [-25.4865, -24.2673] |
| direct | practical_mid_urban | 2742 | 6732 | -3990 | -13.8542 [-14.5069, -13.2325] |
| r17 | practical_mid_urban | 8117 | 3988 | +4129 | +14.3368 [+13.5728, +14.9793] |
| real_gain | practical_mid_urban | 1699 | 8960 | -7261 | -25.2118 [-25.8823, -24.5728] |
| lora_r69_adapt | practical_mid_urban | 2745 | 6779 | -4034 | -14.0069 [-14.6599, -13.3679] |
| direct | practical_low_urban | 3302 | 5429 | -2127 | -7.3854 [-8.0452, -6.7847] |
| r17 | practical_low_urban | 7517 | 3883 | +3634 | +12.6181 [+11.8438, +13.3719] |
| real_gain | practical_low_urban | 2185 | 8472 | -6287 | -21.8299 [-22.5664, -21.1667] |
| lora_r69_adapt | practical_low_urban | 3308 | 5485 | -2177 | -7.5590 [-8.2118, -6.9616] |
| direct | six_scene | 12264 | 45330 | -33066 | -19.1354 [-19.4411, -18.8546] |
| r17 | six_scene | 47844 | 24999 | +22845 | +13.2205 [+12.8229, +13.5718] |
| real_gain | six_scene | 7731 | 54614 | -46883 | -27.1314 [-27.4445, -26.8558] |
| lora_r69_adapt | six_scene | 12285 | 45468 | -33183 | -19.2031 [-19.5185, -18.9328] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | b200_2 | practical_high | 800 | 22 | 303 | -35.1250 |
| by_receiver | r17 | n210_1 | clean | 2000 | 3 | 44 | -2.0500 |
| by_receiver | real_gain | b200_2 | practical_high | 800 | 3 | 319 | -39.5000 |
| by_receiver | lora_r69_adapt | b200_2 | practical_high | 800 | 22 | 303 | -35.1250 |
| by_transmitter | direct | 1 | practical_high | 2879 | 108 | 1456 | -46.8218 |
| by_transmitter | r17 | 5 | practical_high | 2880 | 164 | 1048 | -30.6944 |
| by_transmitter | real_gain | 1 | practical_high | 2879 | 68 | 1525 | -50.6078 |
| by_transmitter | lora_r69_adapt | 1 | practical_high | 2879 | 108 | 1456 | -46.8218 |
| by_day | direct | date_unavailable | practical_high | 28800 | 1075 | 8802 | -26.8299 |
| by_day | r17 | date_unavailable | clean | 28800 | 464 | 442 | +0.0764 |
| by_day | real_gain | date_unavailable | practical_high | 28800 | 728 | 9272 | -29.6667 |
| by_day | lora_r69_adapt | date_unavailable | practical_high | 28800 | 1073 | 8804 | -26.8438 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

## wisig

数据曝光：Historical Main and truth were exposed; prior shared pilot physical IDs are excluded in the subset.

### all_registered（168000 个物理包）

| 视图 | direct | r17 | real_gain | dura_v1 | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 86.5387% | 86.3905% | 85.1988% | 86.6155% | 85.3214% |
| practical_high | 80.6161% | 83.4030% | 79.0804% | 84.3446% | 80.0595% |
| practical_mid | 78.1119% | 81.4048% | 75.9238% | 83.0173% | 77.0310% |
| practical_low_suburban | 75.7440% | 79.5988% | 72.7863% | 81.3196% | 74.2018% |
| practical_high_urban | 77.0548% | 82.0869% | 74.9685% | 83.0494% | 75.9292% |
| practical_mid_urban | 62.8113% | 74.4940% | 58.2768% | 75.7208% | 60.2435% |
| practical_low_urban | 51.5827% | 67.3821% | 45.7012% | 68.8089% | 49.1482% |
| six_scene | 70.9868% | 78.0616% | 67.7895% | 79.3768% | 69.4355% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 69.4355% | 79.3768% | -9.9413 | 否 |
| practical_low_urban | 49.1482% | 68.8089% | -19.6607 | 否 |
| clean | 85.3214% | 86.6155% | -1.2940 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 2479 | 4524 | -2045 | -1.2173 [-1.3113, -1.1231] |
| r17 | clean | 2432 | 4228 | -1796 | -1.0690 [-1.1661, -0.9792] |
| real_gain | clean | 4277 | 4071 | +206 | +0.1226 [+0.0244, +0.2334] |
| dura_v1 | clean | 2496 | 4670 | -2174 | -1.2940 [-1.3940, -1.1964] |
| direct | practical_high | 4355 | 5290 | -935 | -0.5565 [-0.6726, -0.4464] |
| r17 | practical_high | 8465 | 14082 | -5617 | -3.3435 [-3.5161, -3.1743] |
| real_gain | practical_high | 5863 | 4218 | +1645 | +0.9792 [+0.8702, +1.0994] |
| dura_v1 | practical_high | 8464 | 15663 | -7199 | -4.2851 [-4.4643, -4.1226] |
| direct | practical_mid | 5672 | 7488 | -1816 | -1.0810 [-1.2208, -0.9452] |
| r17 | practical_mid | 9688 | 17036 | -7348 | -4.3738 [-4.5715, -4.1845] |
| real_gain | practical_mid | 8019 | 6159 | +1860 | +1.1071 [+0.9625, +1.2483] |
| dura_v1 | practical_mid | 9592 | 19649 | -10057 | -5.9863 [-6.1947, -5.7940] |
| direct | practical_low_suburban | 7091 | 9682 | -2591 | -1.5423 [-1.6929, -1.4006] |
| r17 | practical_low_suburban | 10529 | 19596 | -9067 | -5.3970 [-5.5989, -5.2083] |
| real_gain | practical_low_suburban | 10378 | 8000 | +2378 | +1.4155 [+1.2612, +1.5601] |
| dura_v1 | practical_low_suburban | 10862 | 22820 | -11958 | -7.1179 [-7.3298, -6.9238] |
| direct | practical_high_urban | 5603 | 7494 | -1891 | -1.1256 [-1.2607, -1.0018] |
| r17 | practical_high_urban | 8647 | 18992 | -10345 | -6.1577 [-6.3411, -5.9797] |
| real_gain | practical_high_urban | 7718 | 6104 | +1614 | +0.9607 [+0.8244, +1.1077] |
| dura_v1 | practical_high_urban | 8907 | 20869 | -11962 | -7.1202 [-7.3298, -6.9149] |
| direct | practical_mid_urban | 10627 | 14941 | -4314 | -2.5679 [-2.7566, -2.3797] |
| r17 | practical_mid_urban | 11229 | 35170 | -23941 | -14.2506 [-14.4822, -14.0268] |
| real_gain | practical_mid_urban | 15909 | 12605 | +3304 | +1.9667 [+1.7535, +2.1625] |
| dura_v1 | practical_mid_urban | 12516 | 38518 | -26002 | -15.4774 [-15.7197, -15.2404] |
| direct | practical_low_urban | 14728 | 18818 | -4090 | -2.4345 [-2.6351, -2.2196] |
| r17 | practical_low_urban | 13497 | 44130 | -30633 | -18.2339 [-18.4924, -17.9613] |
| real_gain | practical_low_urban | 21840 | 16049 | +5791 | +3.4470 [+3.2451, +3.6710] |
| dura_v1 | practical_low_urban | 15330 | 48360 | -33030 | -19.6607 [-19.9406, -19.3814] |
| direct | six_scene | 48076 | 63713 | -15637 | -1.5513 [-1.6267, -1.4718] |
| r17 | six_scene | 62055 | 149006 | -86951 | -8.6261 [-8.7389, -8.5152] |
| real_gain | six_scene | 69727 | 53135 | +16592 | +1.6460 [+1.5658, +1.7233] |
| dura_v1 | six_scene | 65671 | 165879 | -100208 | -9.9413 [-10.0768, -9.8233] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | 14-7 | practical_low_suburban | 24000 | 1010 | 2318 | -5.4500 |
| by_receiver | r17 | 8-8 | practical_low_urban | 24000 | 935 | 6857 | -24.6750 |
| by_receiver | real_gain | 8-8 | clean | 24000 | 85 | 928 | -3.5125 |
| by_receiver | dura_v1 | 8-8 | practical_low_urban | 24000 | 914 | 7538 | -27.6000 |
| by_transmitter | direct | 1 | practical_low_urban | 28000 | 1074 | 5254 | -14.9286 |
| by_transmitter | r17 | 4 | practical_low_urban | 28000 | 347 | 11280 | -39.0464 |
| by_transmitter | real_gain | 1 | practical_low_urban | 28000 | 1573 | 4424 | -10.1821 |
| by_transmitter | dura_v1 | 4 | practical_low_urban | 28000 | 292 | 11458 | -39.8786 |
| by_day | direct | 2021_03_08 | practical_mid_urban | 42000 | 2239 | 3690 | -3.4548 |
| by_day | r17 | 2021_03_08 | practical_low_urban | 42000 | 2671 | 11083 | -20.0286 |
| by_day | real_gain | 2021_03_15 | clean | 42000 | 1301 | 1601 | -0.7143 |
| by_day | dura_v1 | 2021_03_08 | practical_low_urban | 42000 | 2954 | 12133 | -21.8548 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

### development_excluded（154032 个物理包）

| 视图 | direct | r17 | real_gain | dura_v1 | fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 86.2470% | 86.0912% | 84.8999% | 86.3223% | 85.0739% |
| practical_high | 80.4242% | 83.0821% | 78.8641% | 84.0585% | 79.8490% |
| practical_mid | 77.9007% | 81.0708% | 75.7180% | 82.7400% | 76.8133% |
| practical_low_suburban | 75.5376% | 79.3004% | 72.5836% | 81.0072% | 74.0009% |
| practical_high_urban | 76.8542% | 81.7739% | 74.7845% | 82.7640% | 75.7492% |
| practical_mid_urban | 62.6766% | 74.2060% | 58.1554% | 75.4285% | 60.1667% |
| practical_low_urban | 51.5179% | 67.1399% | 45.7275% | 68.5384% | 49.1372% |
| six_scene | 70.8185% | 77.7622% | 67.6389% | 79.0894% | 69.2860% |

| 验收指标 | 候选 | 最高可用对照 | 差（百分点） | 达到 |
| --- | ---: | ---: | ---: | --- |
| six_scene | 69.2860% | 79.0894% | -9.8034 | 否 |
| practical_low_urban | 49.1372% | 68.5384% | -19.4012 | 否 |
| clean | 85.0739% | 86.3223% | -1.2484 | 否 |

| 对照 | 视图 | 改对 | 改错 | 净变化 | 差及 95% 区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| direct | clean | 2358 | 4165 | -1807 | -1.1731 [-1.2790, -1.0738] |
| r17 | clean | 2317 | 3884 | -1567 | -1.0173 [-1.1186, -0.9153] |
| real_gain | clean | 4018 | 3750 | +268 | +0.1740 [+0.0565, +0.2831] |
| dura_v1 | clean | 2374 | 4297 | -1923 | -1.2484 [-1.3569, -1.1485] |
| direct | practical_high | 3992 | 4878 | -886 | -0.5752 [-0.6960, -0.4609] |
| r17 | practical_high | 7939 | 12919 | -4980 | -3.2331 [-3.4142, -3.0544] |
| real_gain | practical_high | 5406 | 3889 | +1517 | +0.9849 [+0.8634, +1.1076] |
| dura_v1 | practical_high | 7906 | 14390 | -6484 | -4.2095 [-4.3939, -4.0193] |
| direct | practical_mid | 5205 | 6880 | -1675 | -1.0874 [-1.2192, -0.9478] |
| r17 | practical_mid | 9051 | 15609 | -6558 | -4.2576 [-4.4374, -4.0576] |
| real_gain | practical_mid | 7362 | 5675 | +1687 | +1.0952 [+0.9536, +1.2401] |
| dura_v1 | practical_mid | 8914 | 18043 | -9129 | -5.9267 [-6.1098, -5.7157] |
| direct | practical_low_suburban | 6526 | 8893 | -2367 | -1.5367 [-1.7036, -1.3900] |
| r17 | practical_low_suburban | 9803 | 17966 | -8163 | -5.2995 [-5.5165, -5.0859] |
| real_gain | practical_low_suburban | 9532 | 7349 | +2183 | +1.4172 [+1.2484, +1.5737] |
| dura_v1 | practical_low_suburban | 10118 | 20910 | -10792 | -7.0063 [-7.2336, -6.7849] |
| direct | practical_high_urban | 5160 | 6862 | -1702 | -1.1050 [-1.2433, -0.9699] |
| r17 | practical_high_urban | 8083 | 17363 | -9280 | -6.0247 [-6.2247, -5.8280] |
| real_gain | practical_high_urban | 7106 | 5620 | +1486 | +0.9647 [+0.8245, +1.1128] |
| dura_v1 | practical_high_urban | 8285 | 19090 | -10805 | -7.0148 [-7.2186, -6.8070] |
| direct | practical_mid_urban | 9749 | 13615 | -3866 | -2.5099 [-2.7027, -2.3268] |
| r17 | practical_mid_urban | 10451 | 32076 | -21625 | -14.0393 [-14.3029, -13.7828] |
| real_gain | practical_mid_urban | 14636 | 11538 | +3098 | +2.0113 [+1.8061, +2.2166] |
| dura_v1 | practical_mid_urban | 11662 | 35170 | -23508 | -15.2618 [-15.5105, -15.0157] |
| direct | practical_low_urban | 13519 | 17186 | -3667 | -2.3807 [-2.5885, -2.1437] |
| r17 | practical_low_urban | 12553 | 40283 | -27730 | -18.0028 [-18.2756, -17.7301] |
| real_gain | practical_low_urban | 20030 | 14778 | +5252 | +3.4097 [+3.1889, +3.6590] |
| dura_v1 | practical_low_urban | 14242 | 44126 | -29884 | -19.4012 [-19.6881, -19.0920] |
| direct | six_scene | 44151 | 58314 | -14163 | -1.5325 [-1.6088, -1.4539] |
| r17 | six_scene | 57880 | 136216 | -78336 | -8.4762 [-8.5995, -8.3528] |
| real_gain | six_scene | 64072 | 48849 | +15223 | +1.6472 [+1.5650, +1.7259] |
| dura_v1 | six_scene | 61127 | 151729 | -90602 | -9.8034 [-9.9218, -9.6704] |

各分组与每个对照的最小差值如下；差值为正表示该维度没有低于该对照的分组。

| 分组维度 | 对照 | 分组 | 视图 | 物理包 | 改对 | 改错 | 差（百分点） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| by_receiver | direct | 14-7 | practical_low_suburban | 22261 | 934 | 2143 | -5.4310 |
| by_receiver | r17 | 8-8 | practical_low_urban | 22263 | 857 | 6346 | -24.6553 |
| by_receiver | real_gain | 8-8 | clean | 22263 | 80 | 847 | -3.4452 |
| by_receiver | dura_v1 | 8-8 | practical_low_urban | 22263 | 848 | 6969 | -27.4940 |
| by_transmitter | direct | 1 | practical_low_urban | 25977 | 1004 | 4878 | -14.9132 |
| by_transmitter | r17 | 4 | practical_low_urban | 25972 | 327 | 10468 | -39.0459 |
| by_transmitter | real_gain | 1 | practical_low_urban | 25977 | 1465 | 4096 | -10.1282 |
| by_transmitter | dura_v1 | 4 | practical_low_urban | 25972 | 274 | 10625 | -39.8545 |
| by_day | direct | 2021_03_08 | practical_mid_urban | 37044 | 1958 | 3218 | -3.4014 |
| by_day | r17 | 2021_03_08 | practical_low_urban | 37044 | 2410 | 9725 | -19.7468 |
| by_day | real_gain | 2021_03_15 | clean | 37044 | 1193 | 1439 | -0.6641 |
| by_day | dura_v1 | 2021_03_08 | practical_low_urban | 37044 | 2663 | 10610 | -21.4529 |

完整分组结果见 groups.csv；分组差异按物理包样本数解释。

