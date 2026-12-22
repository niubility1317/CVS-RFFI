# WiSig 与 LoRa 联合恢复器

当前定版为 **PAGR-Net v1.0（逐包自适应增益恢复网络）**，实验原编号为 `BAG42`。每侧 559,019 个参数，两侧采用同一结构和增益公式，按各自的原生 IQ 长度加载独立权重。

- [方法、参数、训练链路与测试结果](../../docs/PAGR_NET_V1.md)
- [结构与训练精简说明](../../docs/PAGR_NET_V1_TRAINING.md) · [交互结构图](../../docs/PAGR_NET_V1_MAP.html) · [固定配方复训模块](pagr_v1_fit.py)
- [定版配置与两侧权重文件名](../../configs/iq_joint_current_recovery.json)
- [紧凑学生与蒸馏目标](btl1_residual.py) · [训练入口](btl1_residual_run.py)
- [逐包增益与最终前向](btl1_adaptive.py) · [校准和导出](btl1_adaptive_run.py)
- [冻结测试记录与分场景结果](../../automation_reports/CV-SincNet/20261222-phase1-btl1-adaptive-wisig-lora-m48-r02/overview.md)

本定版仅适用于本目录的 WiSig 与 LoRa 联合恢复路线。复用权重时沿用 `BAG42`、`BLR22` 和 `BTL1` 的原始键。独立包中的 `recovery.py` 提供加载和推理接口。历史训练入口依赖原数据与运行目录。
