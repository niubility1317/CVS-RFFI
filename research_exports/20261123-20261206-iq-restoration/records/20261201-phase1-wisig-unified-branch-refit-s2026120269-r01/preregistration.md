# WiSig 统一恢复器前端与实增益联合微调

新增共同候选使用原 UnifiedInheritedFusion，保持双侧原生 I/Q、冻结原默认头和 0.90 硬直通规则。合法迁移固定源版 80c0c87dd90fe8cd7e5e8da592b452763a933fc1 的两个恢复分支与门控。正式父版本 fd8b59f799243861894d6cd7381d56fef34d437d 只用于固定结构、部署口径和匹配对照。DURA v1.0 只做评估对照。两侧共同更新本地包级时频恢复、逐频实增益、R02、R07 和原门控，固定 R17 三段先验。用各自冻结默认头的软分布重点学习源端受扰困难包，约束相对原分支变差，并保持每条原分支的 clean IQ 和判决分布。选路训练看完整分支的风险，部署仍只按原规则挑一条完整输出。

在同契约的已冻结源缓存各复用 2560 个 U 包。LoRa 使用 W24 E104，WiSig 使用 Tri-SIG-TIME SSL F0。仅匹配软分布，硬伪标签为 0，训练无源 U 真实 TX、源 V、目标 IQ、真值或统计。两侧固定 640 步 AdamW，批量 4／24，分别固定种子 2026120261／2026120269。前向和评分使用同一冻结默认头。每侧先以真实源包验证权重、缓存教师与实际前向和反传。技术异常停止受影响分支并保留产物。

LoRa rtl_5 使用本目标内前两个登记面板的 500 包物理补集（300 加 1200 排除）。WiSig 14-7 固定从本目标已登记的 18000 包之外取 1200 包。两个历史完整矩阵均已曝光。每侧以同包 clean 和 practical_low_urban 盲预测与输入直通、旧统一恢复器、DURA、数据集匹配实增益及新版两条分支对照。全部预测固定后再独立读真值评分。对 DURA 和实增益分别要求低城区总净增至少 5／12、每半至少 2／4、clean 最多净损 1／3 包。未满足即留档，不启动该臂全矩阵。正式接收机、七景及 RX/TX/日分组目标沿用正式目标。

工作目录为 `n607-project:/releases/20261201-phase1-wisig-unified-branch-refit-s2026120269-r01-release`。固定 N607 FP32 且关闭 TF32。本次卡位为 3，至少 8192 MiB 可用显存。运行入口为 `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_unified_branch_refit dispatch n607-project:/releases/20261201-phase1-wisig-unified-branch-refit-s2026120269-r01-release/runtime.json`，同目录内身份和源码按唯一 Git 提交固定。输出为 `n607-project:/runs/20261201-phase1-wisig-unified-branch-refit-s2026120269-r01`。预期为 panel.json、stage 日志、model.pt、fit.json、source-b1.json、screen.npz 及冻结状态，再另行真值评分。
Git bbfc1f3e9ff16c860b691b4d585e404f2d140537.
