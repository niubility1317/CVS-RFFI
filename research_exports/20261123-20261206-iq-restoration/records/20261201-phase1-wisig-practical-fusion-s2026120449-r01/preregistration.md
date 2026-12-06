# WiSig Practical 双观测连续融合

## 结构

Practical 优先。共享逐包连续融合。三个候选为直通、原生实增益、DURA 信道约束的投影恢复输出。第三路在 LoRa 以实增益为锚，在 WiSig 以 R17 后验为锚。保持同一结构、各侧原生 I/Q 和冻结默认头。

## 来源和训练

以各自合法原统一模型初始化，更新新频域头、R17 三段先验和逐包置信头。使用 6,480 个合法源 U 的已核验两份 Practical 观测，复用缓存 20261201-phase1-wisig-unified-source-coverage-s2026120369-r02。冻结 Tri-SIG-TIME SSL F0 提供同包 clean 软分布。相较十族版，不采样其他干扰源条件，并增加 Clean 相对直通的 KL 保持（权重 3）及软排序（权重 0.5）。固定 960 步，batch 15、种子 2026120449，AdamW 0.0004／0.000025／0.0008。无硬伪标签、源 U 真 TX、源 V 或目标进入训练。

## Clean 与低城区

固定 index-7 的 1,200 个物理包，选择种子 2026120449。20-1 固定排除指纹版和十族对照共 1,400 个已登记包，用剩余包固定抽样。历史完整测试已有曝光。双方全部预测固定后独立评分。相对 DURA 和原实增益分别要求 Practical 低城区总净增至少 12 包、两半各至少 4 包、Clean 最多净损 3 包。达到后才登记全接收机七景。

## 执行

N607 GPU 3，预检至少 8,192 MiB，FP32 和 TF32 关闭。Git `004c60208b3111c291e5d90317519bf24d37951e`。工作目录 `n607-project:/releases/20261201-phase1-wisig-practical-fusion-s2026120449-r01-release`。命令 `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_practical_fusion_run dispatch n607-project:/releases/20261201-phase1-wisig-practical-fusion-s2026120449-r01-release/runtime.json`。不可覆盖输出路径 `n607-project:/runs/20261201-phase1-wisig-practical-fusion-s2026120449-r01`。源缓存、实际权重烟测、非有限梯度、原生 I/Q 或配对预测完整性失败时停止对应 run，保留已有产物。
