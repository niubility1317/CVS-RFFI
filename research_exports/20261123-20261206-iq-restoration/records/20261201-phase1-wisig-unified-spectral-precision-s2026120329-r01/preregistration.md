# WiSig 实增益与 MAP 频域先验

## 方法

源域已冻结的原统一恢复器为初始权重。实增益分支和 R02/R07 用逐包观测产生共享特征。一个新频域头给三段 R17 的 MAP 先验输出 0.5 至 2 倍的正实精度，同时给原实增益输出施加 0.9 至 1.1 倍保相位调节。头以单位乘子起始。似然、三段两步 CG、原相位跟踪和原门控沿用父版。路由仍以 0.90 为直通阈值，否则选择权重较高的完整恢复分支。

## 源训练

每侧只使用 2,560 个同合同源 U 包的 clean 和两份配对观测。WiSig 使用两份按合法源 RX 和日期会话生成的 25 MHz／2,450 MHz residual/post-sync/no-EQ 观测。使用冻结 WiSig Tri-SIG-TIME SSL F0 的软分布指导恢复，不读取源 U 真 TX、源 V、硬伪标签、目标 IQ、目标统计或真值。仅训练新频域头和三段 MAP 先验。AdamW 对头和先验的学习率分别为 0.0005 和 0.000025，权重衰减 0.0001，梯度裁剪 1。沿用两观测困难视图、同包一致性及源端保持损失。固定 960 步、批大小 20、种子 2026120329，最终一步冻结。

## 实际测试及晋级

固定接收机 14-7 的 1,200 个包。以数据覆盖、两条同口径对照齐备和可用发展包容量为依据，排除本目标此前登记的 20,400 个同接收机包。历史全量已经评分曝光。评测 clean 和 practical_low_urban。直通、正式原统一版、DURA、匹配实增益和新版两条独立分支按同包比较。双侧全部预测冻结后再接独立真值。对 DURA 和实增益分别要求低城区总净增至少 12 包、各固定半区净增至少 4 包，clean 最多净损 3 包。只有通过才打开对应全接收机七景预测。

## 执行

N607 GPU 7，启动时要求至少 8,192 MiB 可用。CVS-RFFI 环境，FP32 关闭 TF32。提交 `47429667a8e927401cd83fc7a6ffc8dbf4450f55`。工作目录 `n607-project:/releases/20261201-phase1-wisig-unified-spectral-precision-s2026120329-r01-release`。命令 `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision_run dispatch n607-project:/releases/20261201-phase1-wisig-unified-spectral-precision-s2026120329-r01-release/runtime.json`。不可覆盖结果目录 `n607-project:/runs/20261201-phase1-wisig-unified-spectral-precision-s2026120329-r01`。 数据身份或源输入不符、真实权重烟测失败、非有限损失或梯度、原生 I/Q 契约不符或预测不完整时停止该 run 并保留产物。预期产物包括登记面板、训练和预测日志、冻结权重、两景预测、实测时延及独立评分。
