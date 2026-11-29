# 共用 DURA 实增益：扩展源 U 训练

**2026-11-30 资格更新：**WiSig DURA v1 波形教师来源现列 `CHECKPOINT_PROVENANCE_UNVERIFIED`，该 WiSig worker 已停止；LoRa 继续，原产物保留。见 [教师资格复核](SHARED_WISIG_TEACHER_ELIGIBILITY_20261130.md)。

## 假设与候选

原 LoRa 实增益版本在同源合同下继承 18000 步父版并续训 36000 步，每步各有 8 个 L 和 U 样本。当前共同结构双教师版本各训练 10000 步，LoRa 每步 2 个 U、WiSig 每步 16 个 U；两者训练预算与数据构成存在显著差异，不能据此确定性能原因。已曝光的其他重训融合结果有明显场景与分组退化，见 `SHARED_EXPERT_DISTILLATION_20261129.md` 和各自正式报告。

本版本检验更长训练和更多 LoRa 源 U 样本是否改善共同恢复器。它使用完全相同的 `ScratchRelaxedDuraRealGain`、逐包部署规则和双教师损失，两个数据集分别从随机或物理恒等初值重新训练；不加载历史恢复权重作为初始化。LoRa 训练 batch 由 2 改为 4，WiSig 保持 16；两侧均固定 36000 步末步。模型、数据、扰动种子分别 2026112979、2026112981、2026112980；AdamW 3e-4、权重衰减 1e-4、余弦末值 3e-5。相对上一版本同时改变训练长度、学习率日程和 LoRa batch，结果不能分解为单因素效应。

## 权限与测试

只使用各数据集合法源 U 的通用随机 FIR、相位、噪声模拟配对；隐藏 U 的真实 TX，不读源 V、目标 IQ、目标真值或目标统计。LoRa W24 E104 和 WiSig Tri-SIG-TIME SSL F0 默认头为用户授权的冻结识别教师；LoRa 原生实增益和 WiSig DURA v1 为同契约冻结波形教师，训练后均不参与推理。训练时记录伪标签和识别间隔样本数以及成本；教师的历史训练成本另行披露。

冻结后直接按用户要求运行事先登记的正式测试：LoRa 15 接收机、30000 物理包，WiSig cross_rx 126000 与 cross_both 42000 物理包，各覆盖 clean 和六种 practical。复用同包冻结对照；全部预测固定后独立评分，给出逐景、同包改对改错、接收机分层包配对区间和 RX/TX/day 分组，并分别以六景均值、低城区及 clean 相对同口径较强可用对照判断。历史目标测试已经曝光，本次是研发性正式评估；不能将开发包排除后自动称为未曝光确认集。

## 发布

训练 run 为 `20261130-phase1-shared-extended-s2026112979-r01`，代码身份为实际发布 Git commit，N607 CUDA FP32 / TF32 off，目标 GPU 0/5、每卡至少 8192 MiB 空闲且每卡一个本 run worker。独立输出根 `runs/<run>`，worker 首步使用真实教师和源 U 执行 no-query 正反向检查，PASS 立即继续；不得覆盖输出或干预其他 owner。身份／数据契约错误、输出冲突、非有限损失或梯度、非法目标访问及无法产生合法预测时仅停止受影响 run，保留产物。预期两侧 `model.pt`、`fit.json`、各 worker 日志和 `state.json`；完整测试、独立评分及时延另用独立 run。

执行入口：`python -m experiments.pamf_lora_main.shared_extended_train publish`，参数指定本工作树、独立 release 输出、已登记源上下文与 N607 SSH 配置；发布器记录解析后的命令、环境和路径。训练完成及源损失变化不作为性能结论。

正式预测 run `20261130-phase1-shared-extended-formal-s2026112979-r01` 等待两侧同一训练 run 固定末步，再于 GPU 3/7 各运行一个 worker，使用逐数据集真实 checkpoint 的源 U no-query smoke；两卡各需至少 8192 MiB 空闲。沿用 `20261129-phase1-shared-jointfailure-formal-s2026112957-r03` 固定的同包对照；全部候选和对照预测固定后才由 `20261130-phase1-shared-extended-formal-score-s2026112979-r01` 独立接入真值。LoRa 真值侧在本地 CPU，WiSig 真值侧在 N607 CPU。

`20261130-phase1-shared-extended-latency-s2026112979-r01` 在两侧权重冻结后使用合法源 U，检查批量 1 和 2 的预测一致性，再使用 GPU 0/5 任一满足 8192 MiB 空闲的卡预热 10 次、同步测量 100 次单包恢复加默认头预测，记录平均、中位、P95 与设备和共享负载。三个 run 的 release 和输出根独立，任何技术失败保留状态与产物；测试分数不触发重跑或重选。

评分完成后使用 `experiments.pamf_lora_main.shared_extended_report` 同时核验两侧 36000 步、各自 batch、源 U 曝光数、冻结来源及独立时延身份，生成逐景、配对和分组分析；不得将旧版技术替代权重的路径写入本版报告。
