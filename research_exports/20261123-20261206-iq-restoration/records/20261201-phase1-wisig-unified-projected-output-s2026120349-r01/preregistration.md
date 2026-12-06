# WiSig 信道一致性约束的融合输出

## 方法

沿用源端固定的原统一版和原生 I/Q 契约。以源两观测预先确定的R17 后验分支为起点。新增频域头学习两组实增益，分别乘分支差和估计反投影残差。修正最多占起点 IQ 范数的 12%。同包估计的 R02/R07 信道限制修正步长，接收残差平方的增加量最多为估计噪声方差总量的 2%。新头从零修正开始。部署为单一修正输出，直接优化该输出并保留两分支的诊断预测。

## 源训练

使用当前方法已获授权的 2,560 个同合同源 U 包。按源 RX／日期会话模拟的两份 25 MHz／2,450 MHz residual/post-sync/no-EQ 源观测。冻结 Tri-SIG-TIME SSL F0 和原默认头，使用源 clean 软分布、两视图难例和基线保持损失。使用最终输出的完整损失及辅助支路 0.20 权重。更新新增频域头和三段 R17 先验。头／先验 AdamW 学习率 0.0004／0.000025，权重衰减 0.0001，梯度裁剪 1。固定 1080 步、种子 2026120349 和批大小 20。源 U 真 TX、硬伪标签、源 V、目标 IQ、标签和统计均未进入训练。

## 实际测试和晋级线

以接收机覆盖、剩余开发包数量和同口径对照是否齐备固定 14-7。1,200 个物理包的 Clean 和 practical_low_urban。排除本目标已登记的 21,600 个同接收机开发包。历史完整矩阵已评分曝光。直通、原正式统一版、DURA、同数据集的实增益按同包比较。两侧全部预测固定后独立接入真值。对 DURA 和实增益分别要求低城区总净增至少 12 包、固定两半均净增至少 4 包，Clean 最多净损 3 包，达标后才进正式七景。

## 执行

N607 GPU 7，预检至少 8,192 MiB 可用。CVS-RFFI 环境 FP32，关闭 TF32。提交 `a15400ab28c8be9dfc752e49f6b58bf80ab424df`。工作目录 `n607-project:/releases/20261201-phase1-wisig-unified-projected-output-s2026120349-r01-release`。命令 `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_unified_projected_output_run dispatch n607-project:/releases/20261201-phase1-wisig-unified-projected-output-s2026120349-r01-release/runtime.json`。不可覆盖输出路径 `n607-project:/runs/20261201-phase1-wisig-unified-projected-output-s2026120349-r01`。源合同、真实无目标权重烟测、非有限损失或梯度、原生 I/Q 契约或两景预测不完整时停止该 run，保留产物。预期产物为面板、烟测与训练日志、冻结权重、两景预测、时延、独立评分和配对分析。
