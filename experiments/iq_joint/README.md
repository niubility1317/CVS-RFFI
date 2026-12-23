# WiSig 与 LoRa 联合恢复器

**最终版本为 PAGR-Net（PGT2）**。本路线后续默认使用 PGT2 做推理、复训和对照。两侧结构相同，每侧 559,019 个参数，按原生 IQ 长度加载独立权重。

- [最终版说明和实测结果](../../docs/PAGR_NET_PGT2.md) · [当前配置](../../configs/iq_joint_current_recovery.json)
- [单段复训入口](pagr_lcf_single.py) · [固定增益与最终前向](pagr_edit_balance.py)
- [历史版 BAG42](../../docs/PAGR_NET_V1.md) · [历史训练链路](../../docs/PAGR_NET_V1_TRAINING.md) · [历史配置](../../configs/iq_joint_bag42.json)

## LCF1 单段直蒸

[三批 216 个直蒸版本的同包对照](../../automation_reports/CV-SincNet/20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01/summary.md) · [交互比较](../../automation_reports/CV-SincNet/20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01/all.html)

[单段复训函数](pagr_lcf_single.py)保留 LCF1 的同侧先验、周期基、十二路编辑监督和末步冻结。以已训练的 LCF1 为起点，每侧只拟合一次 C0，共 4,800 步，随后回放同批源监督做一次四方向联合校准。PGD0 是原始导出的配方编号。PGT0 与 PGT2 复用相同的主体和增益层，固定读出参数不同。

在已登记的项目训练工作进程中调用 `fit_single(side, root, key="PGT2")`。每侧使用独立进程，指定新输出根。默认从原始 R148 缓存提取同侧 LCF1 的 16 个监督分片，设置 `reuse_cache=True` 可直接读取 PGD 首批的同侧 LCF1 分片。函数只生成该侧 C0 和一个导出版本。测试按新 run 逐侧冻结七景预测后独立评分。该入口不加载 SFX5、RCA5、BTL1 或 BAG42 权重。

单段路径沿用项目的源包、冻结 PAMF 及物理划分。已用实际 C0 和已求得的增益重建两侧 PGT0、PGT2 并逐张量核对。精简函数的全预算复训未重复执行。BAG42 保留为历史对照。
