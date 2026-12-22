# WiSig 与 LoRa 联合恢复器

当前定版为 **PAGR-Net v1.0（逐包自适应增益恢复网络）**，实验原编号为 `BAG42`。每侧 559,019 个参数，两侧采用同一结构和增益公式，按各自的原生 IQ 长度加载独立权重。

- [方法、参数、训练链路与测试结果](../../docs/PAGR_NET_V1.md)
- [结构与训练精简说明](../../docs/PAGR_NET_V1_TRAINING.md) · [交互结构图](../../docs/PAGR_NET_V1_MAP.html) · [固定配方复训模块](pagr_v1_fit.py)
- [定版配置与两侧权重文件名](../../configs/iq_joint_current_recovery.json)
- [紧凑学生与蒸馏目标](btl1_residual.py) · [训练入口](btl1_residual_run.py)
- [逐包增益与最终前向](btl1_adaptive.py) · [校准和导出](btl1_adaptive_run.py)
- [冻结测试记录与分场景结果](../../automation_reports/CV-SincNet/20261222-phase1-btl1-adaptive-wisig-lora-m48-r02/overview.md)

本定版仅适用于本目录的 WiSig 与 LoRa 联合恢复路线。复用权重时沿用 `BAG42`、`BLR22` 和 `BTL1` 的原始键。独立包中的 `recovery.py` 提供加载和推理接口。历史训练入口依赖原数据与运行目录。

## LCF1 单段直蒸候选

[三批 216 个直蒸版本的同包对照](../../automation_reports/CV-SincNet/20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01/summary.md) · [交互比较](../../automation_reports/CV-SincNet/20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01/all.html)

[单段复训函数](pagr_lcf_single.py)保留 LCF1 的同侧先验、周期基、十二路编辑监督和末步冻结。以已训练的 LCF1 为起点，每侧只拟合一次 C0，共 4,800 步，随后回放同批源监督做一次四方向联合校准。PGD0 是原始导出的配方编号。PGT0 与 PGT2 复用相同的主体和增益层，固定读出参数不同。

在已登记的项目训练工作进程中调用 `fit_single(side, root, key="PGT0")`。每侧使用独立进程，指定新输出根。默认从原始 R148 缓存提取同侧 LCF1 的 16 个监督分片，设置 `reuse_cache=True` 可直接读取 PGD 首批的同侧 LCF1 分片。函数只生成该侧 C0 和一个导出版本。测试按新 run 逐侧冻结七景预测后独立评分。该入口不加载 SFX5、RCA5、BTL1 或 BAG42 权重。

单段路径沿用项目的源包、冻结 PAMF 及物理划分。已用实际 C0 和已求得的增益重建两侧 PGT0、PGT2 并逐张量核对。精简函数的全预算复训未重复执行。原 BAG42 保持阶段定版。
