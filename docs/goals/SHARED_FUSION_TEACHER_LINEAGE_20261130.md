# 共用融合恢复器的教师来源与历史成本

**2026-11-30 来源状态更新：**本轮使用 WiSig DURA v1 权重作为训练教师的资格现列 `CHECKPOINT_PROVENANCE_UNVERIFIED`，原因及受影响 run 见 [WiSig 教师资格复核](SHARED_WISIG_TEACHER_ELIGIBILITY_20261130.md)。下述历史成本信息保留供追溯，并不授予该教师的当前训练复用资格。

本记录供双教师 10000 步及扩展 36000 步共同结构版本的正式报告使用。两侧新恢复器均独立随机初始化；下列冻结模型仅在合法源 U 模拟配对上提供训练信号，部署时不运行教师。当前任务使用的是识别器指导训练，不声称 F-free。历史教师成本与本轮学生训练成本分别计量；下述不完整耗时不应相加后宣称为完整成本。

## LoRa

- 冻结识别教师为同合同 W24 E104 原默认头，来源 `20261125-phase1-lora-pamf-w24-sat-aug-s2026092702-r01`。其登记为从零训练，按源 clean V 在 E100、E104、E108、E112 中以正确数及 NLL 固定检查点，未使用目标选模；具体训练设置见 [E104 实验配置](E:/type10-7/automation_reports/CV-SincNet/20261125-phase1-lora-pamf-w24-sat-aug-s2026092702-r01/experiment.json)。识别器训练涉及的 L 标签知识通过教师间接传递，本轮不读取 U 的真实 TX。
- 冻结波形教师为 `20261128-phase1-lora-raw8192-frequency-quadrature-s2026113037-r01/frequency_inphase_native/model.pt` 的原生实增益。其可追溯恢复器链包括源 U-Net 24000 步、clean 伪标签续训 6000 步、W24 强扰动续训 10000 步、原生 8192 点续训 18000 步，最后实增益续训 36000 步，合计所列阶段 94000 次更新。源角色和完整父项分别见 [W24 强扰动报告](E:/type10-7/automation_reports/CV-SincNet/20261127-phase1-lora-w24-strong-source-s2026112997-r01/report.md)、[原生 8192 点报告](E:/type10-7/automation_reports/CV-SincNet/20261127-phase1-lora-raw8192-e104-strong-s2026113011-r01/report.md)和[实增益报告](E:/type10-7/automation_reports/CV-SincNet/20261128-phase1-lora-raw8192-frequency-quadrature-s2026113037-r01/report.md)。这些历史阶段使用各自已登记的源 L 标签和源 U clean 伪标签；该历史权限不自动扩展当前共同方法。
- 原实增益实验预先登记实增益和复增益两行均在 36000 步冻结并进入 Full；源 V 只作参考，未登记从两行择优的源域选模规则。两行的 Full 结果随后均已公布，本任务按用户指定的实增益机制和路径使用其中实增益行。因此报告须同时披露用户指定及历史目标结果曝光，不应声称该行是在两行之间预先按源 V 选出的胜者，也不应把历史 Full 当作未曝光的确认性测试。
- 可核实的后两段训练时间分别为 91.90 分钟和 162.85 分钟；此前恢复器各段及识别教师的完整墙钟时间未在本记录核全，不能把 254.75 分钟当成教师总成本。实增益续训接受源 U 伪标签 264746/288000 次；采样可重复，次数不代表独立物理包数。原 LoRa 实增益恢复器有 325029 个参数，历史共享 RTX 3090 GPU 0 上单包恢复加 E104 中位时延 43.90 ms、P95 51.77 ms，预热 12 次并测量 40 次；与新版本另次共享负载下测量的时延需分列，不当作同次配对计时。

## WiSig

- 冻结识别教师为 `20261027-phase1-pamf-repl-shuffled-views-m16-r02` 中同合同 Main split、seed 2026092701 的三视图 Tri-SIG-TIME SSL F0 原默认头。对应三视图实验的单模型从零训练 E50、11100 次更新，20＋10＋20 轮；其监督／半监督和默认头来源见[训练报告](E:/type10-7/automation_reports/CV-SincNet/20261027-phase1-pamf-repl-shuffled-views-m16-r02/report.md)。此教师包含源标签和伪标签知识；共同恢复训练本身只访问 U IQ 和教师输出。
- 冻结波形教师为 DURA v1 `20261021-phase1-restoration-R65-four-route-s2026092701-m4-r69/stage2/native_map_prior/final.pt`。R69 从 R65 三阶段父版复制粗恢复、作用估计和先验，再训练 E20／4940 更新；参见 [DURA 机制和来源](../DURA_V1.md)。4940 是该阶段增量，完整教师成本还包括 R65 及其上游训练。
- 当前记录尚未核全该识别器与恢复器各上游阶段的墙钟耗时；对应值保持未知，不以 R69 增量代替全部成本。

## WiSig 匹配实增益对照

正式匹配对照使用 WiSig 自身的 256 点观测，先按 8×32 分组并归一化，再由 WiSig Packet U-Net 生成包级恢复先验和逐频实增益修正；最终连接同合同冻结 Tri-SIG-TIME SSL F0 原默认头。它是 LoRa 机制在 WiSig 输入形态上的独立适配，未加载 LoRa 实增益权重，不能将两者表述成同一组权重。

WiSig Packet U-Net 在本数据集源 U 上从头训练 1600 步、batch 24，固定末步，见 [Packet U-Net 实验登记](E:/type10-7/automation_reports/CV-SincNet/20261127-phase1-lora-wisig-packet-dura-s2026113021-r02/experiment.json)；其输出用于训练独立的实增益模块 2000 步、batch 24，固定末步，见[实增益适配实验登记](E:/type10-7/automation_reports/CV-SincNet/20261128-phase1-dura-realgain-crossdata-s2026112845-r02/experiment.json)和 `experiments/pamf_lora_main/dura_real_gain_fit.py`。两段各使用 52604 个合法源 U 池，冻结记录中的 TX、目标和识别器读取均为 0；实增益续训记录源 U 曝光 48000 次、11233 个新增参数、84.81 秒和峰值 CUDA 分配 57982976 字节。CPU 只读检查实际 Packet U-Net checkpoint 得到 305860 个张量元素，与对应模型参数计数一致；加实增益模块共 317093 个恢复参数，不含识别器。Packet U-Net 的实际墙钟、完整训练成本和本轮同条件对照时延在此保持未知，不把增益模块成本当作完整对照成本。其权重分别为 N607 `runs/20261127-phase1-lora-wisig-packet-dura-s2026113021-r02/wisig/packet_unet.pt` 和 `runs/20261128-phase1-dura-realgain-crossdata-s2026112845-r02/wisig_real_gain/gain.pt`。

在已曝光的 WiSig Main 同包正式对照中，该实增益适配的六景均值、低城区和 clean 分别为 67.7895%、45.7012% 和 85.1988%；同一次 DURA v1 对照分别为 79.3768%、68.8089% 和 86.6155%。数据范围为 cross_rx 126000 与 cross_both 42000 个登记物理包，七景、冻结默认头，具体逐景及配对结果见[同口径正式报告](E:/type10-7/local_artifacts/20261129-phase1-shared-scratch-relaxed-formal-score-s2026112967-r01/analysis/report.md)。这些结果只用于对应数据集和测试条件。

本轮每侧训练的实际源 U 曝光、教师伪标签接受数、耗时与峰值显存以对应冻结权重的 `fit.json` 为准。目标测试已在历史研发中曝光；正式结果应结合曝光背景及同包比较解释。
