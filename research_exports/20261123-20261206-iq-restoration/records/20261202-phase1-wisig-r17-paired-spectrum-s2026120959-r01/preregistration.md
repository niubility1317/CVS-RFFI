# WiSig Practical 同包频谱岭回归筛查

## 候选与源端约定

两侧共用 8 段原生频谱坐标，按相邻两段和 16 个频带共享实系数。候选方向包括 R07 双步物理恢复和锚的差异、接收 IQ 或实增益差异、真实伴随创新和包络调制。每个方向同时使用原相位与正交相位，分别乘实系数。两条合法模拟受扰视图各拟合对同包 Clean 的残差，同时以 0.35 权重约束恢复后包之间的误差。Clean 零目标、岭正则和 25% 相对编辑幅度约束用于保持。按源会话 Clean 的 99% 分位数估计源端保护，再使用当前包 R07 方差逐包启用修正。候选和零增量波形同一次前向读取。

保持 原生 256 点 float32 I/Q、冻结 Tri-SIG-TIME SSL F0 默认头、合法 R17 后验锚。冻结同数据契约来源 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02，固定 R02、R07、原实增益及适用的 R17。用旧合法源 U 的 6480 个物理包及两条 Practical 模拟和同包 Clean，分块 96 累计正规方程，每侧拟合 512 个实系数，一次确定性岭求解，不进行神经网络迭代或选模。没有加载训练识别器，没有使用缓存软标签，也没有读取 U 真 TX、硬伪标签、源 V、目标 IQ 或目标统计。W24 和 Tri-SIG-TIME 仅在冻结后预测检查与测试时调用。固定 DURA v1.0 的目标预测仅作为独立同口径历史比较。

## 实际困难场景和晋级

以历史正式接收机退化选择 14-7（index-2）。种子 2026120789 固定有序 600 个同包样本，在 clean 和 Practical 低城区预测。该面板已有历史曝光。两侧全部预测固定后连接真值独立评分，报告直通、DURA、原实增益、候选、同次前向的零增量锚、历史 R17、逐包改对和改错、配对区间与分组。低城区对每个匹配恢复对照净增至少 6 包、每个固定半区至少增 2 包，clean 相对强对照最多净减 1 包。通过才启动对应数据集正式七景。合法输入、真实源 smoke、设备、数值或预测出现系统错误时停止当前 run，保留原根。

## 发布

Git 26f32ed7306f94261c92a7f61872048d0845112a。N607 GPU 7，至少空闲 6144 MiB，FP32、TF32 关闭。工作目录 n607-project:/releases/20261202-phase1-wisig-r17-paired-spectrum-s2026120959-r01-release。执行 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_paired_spectrum_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-paired-spectrum-s2026120959-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-wisig-r17-paired-spectrum-s2026120959-r01。

本地发布命令 project:/local_envs/phase1-cu128/Scripts/python.exe -m experiments.pamf_lora_main.dura_real_gain_paired_spectrum_run publish --repo n607-project:/dura-real-gain-fusion/CVS-RFFI-repo --output project:\local_artifacts\20261202-phase1-wisig-r17-paired-spectrum-s2026120959-r01\release --context project:\local_artifacts\20261202-phase1-wisig-r17-paired-spectrum-s2026120959-r01\context.json --ssh-config project:/tools/n607_ssh_config --dataset wisig

18 项本地聚焦测试、独立 P0/P1 复核。产物包含真实源原锚对照、固定源拟合与开销、两景预测、源单包时延和独立评分。
