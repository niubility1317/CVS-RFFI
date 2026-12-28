# LCF1 到 PGT2 的研发复盘

**保留 PGT2 作为轻量部署对照。下一轮从 LCF1 级教师研究跨设备恢复和指纹保真。** 旧路线解决了蒸馏成本与部署体积问题，留下的主要问题是已知分类器的收益如何迁移到新发射机、新接收机以及开放集验证。

原始讨论见 [优化 LCF1 结构恢复器](thread://01a29662-c432-77b2-a417-1604686f8ec9?hostId=local)。当前执行入口为 [GOAL_RECOVERY.md](goals/GOAL_RECOVERY.md)，训练机制见 [大教师研究方案](PAGR_LCF1_TEACHER_RESEARCH_20261228.md)。

## 1　旧路线解决了什么

下表来自当时相同的 20% 开发面板。WiSig 每景 33,600 包、LoRa 每景 6,000 包，单识别器种子。每侧各有独立恢复权重。本表 WiSig 受扰输入采用原接收窗，LoRa Full 已补偿。下表只用于沿革比较。

| 里程碑 | 每侧参数量 | WiSig 六景 | LoRa 六景 | 最值得保留的经验 |
|---|---:|---:|---:|---|
| PDV4 | 约 2,782 万 | 78.4162% | 79.2500% | 先测基底，分清新增修正与整条链路的作用 |
| [LCF1](file:///E:/type10-7/automation_reports/CV-SincNet/20261221-phase1-lcf1-pruning-wisig-lora-m8-r01/history.md) | 28,894,871 | 78.9757% | 78.9361% | 冻结 PDV4，接 R149 第 0 组时域修正。WiSig 净多判对 1,128 次，LoRa 净少 113 次 |
| [LCD6](file:///E:/type10-7/automation_reports/CV-SincNet/20261221-phase1-pdv4-lcf1-decision-distill-wisig-lora-m26-r01/overview.md) | 22,015,160 | 78.9782% | 79.0056% | 压缩 23.81%，保留动作决策蒸馏，两侧分别净增 5 和 25 次 |
| [SFX5](file:///E:/type10-7/automation_reports/CV-SincNet/20261221-phase1-lcd6-shared-front-wisig-lora-m12-r02/overview.md) | 14,104,000 | 78.9985% | 78.9500% | 共享前端与编辑表征，注意两侧权衡 |
| [DCR4](file:///E:/type10-7/automation_reports/CV-SincNet/20261221-phase1-sfx5-curve-guard-wisig-lora-m24-r01/overview.md) | 13,814,787 | 79.0035% | 78.9472% | 决策层、方向网络和困难响应分步压缩。相对 SFX5 分别多 10 次、少 1 次 |
| [BTL1](file:///E:/type10-7/automation_reports/CV-SincNet/20261222-phase1-btf23-factor-wisig-lora-m48-r01/overview.md) | 8,876,052 | **79.3323%** | **79.0056%** | 保留观测通路的较大容量参考 |
| [BAG42](file:///E:/type10-7/automation_reports/CV-SincNet/20261222-phase1-btl1-adaptive-wisig-lora-m48-r02/overview.md) | 559,019 | 78.8323% | 78.5528% | PAGR-Net v1.0。BLR22 加 304 个逐包增益参数 |
| [PGT0](file:///E:/type10-7/automation_reports/CV-SincNet/20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01/summary.md) | 559,019 | 78.8636% | 78.5833% | 单段直蒸，在两个数据集上都超越 BAG42 |
| [PGT2](file:///E:/type10-7/automation_reports/CV-SincNet/20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01/summary.md) | 559,019 | **78.9628%** | 78.5639% | 双侧等权 78.76334%，用户指定的最终轻量版 |

**经验一，保护真实决策。** [第一轮结构剪枝](file:///E:/type10-7/automation_reports/CV-SincNet/20261221-phase1-lcf1-pruning-wisig-lora-m8-r01/overview.md)移除冗余的 LCP0 在两侧共 277,200 次判断中与原版一致。深剪后加波形蒸馏只修复了部分识别错误。后续保留 SRK1 和 PDV4 的动作选择与回退，LCD6 净收益虽小，说明先保护能力、再压缩内部表征更稳妥。对新教师同样应记录把原本正确的包改错了多少。

**经验二，分开统计参数、存储和计算。** [TWC3](file:///E:/type10-7/automation_reports/CV-SincNet/20261221-phase1-dcr4-tied-wisig-lora-m32-r02/overview.md) 只含 442,022 个独立浮点系数，另有 13,371,656 个离散索引，展开后仍是 13,534,467 个位置。旧版 [293 个小模型的对照](file:///E:/type10-7/docs/PAGR_NET_V1.md) 中 BAG42 在较弱侧的性能保持率最高，但没有版本同时通过相对 DCR4 两侧各下降至多 0.03% 的历史要求。这一约束已退出大教师研发目标。

**经验三，最终部署网络与训练祖先分开描述。** 从已有 LCF1 出发，经 LCD6、SFX5、DCR4、RCA5、BTL1、BLR22 到 BAG42，包含 5 段梯度日程，共 14,656 步。中间还包含解析重建和增益校准。[整条训练链](file:///E:/type10-7/docs/PAGR_NET_V1_TRAINING.md)与每个版本的实际推理结构分别记录。

## 2　为什么最后选了 PGT2

[单段蒸馏研究](file:///E:/type10-7/automation_reports/CV-SincNet/20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01/summary.md)共比较 72 个 PGD、96 个 PGE、48 个 PGT 读出版本。前两批比较 LCF1、SFX5、RCA5 三个教师，第三批集中测试 LCF1 的增益分配。216 个版本复用主体和校准结果，不代表 216 次独立训练。

- 直接从每侧 LCF1 蒸馏 C0，训练 4,800 步，源端拟合四方向增益。与 BAG42 的历史链相比，梯度日程由 5 段缩至 1 段，步数减少 67.25%。两种计算都从已有 LCF1 起算。
- PGT0 和 PGT2 是其中两侧同时超过 BAG42 的两个版本。PGT0 较弱侧相对保持更好，PGT2 双侧均值更高。PGT2 比 BAG42 在 WiSig 和 LoRa 分别多判对 263 和 4 次。两侧干净输入分别少判对 196 和 23 次。
- PGT2 四个基础系数为 1、1.04、1、2.25，逐包线性修正裁到 ±0.6 后乘 0.25。模型参数较 LCF1 减少 98.07%。复训入口和加载要求见 [PGT2 定义](file:///E:/type10-7/docs/PAGR_NET_PGT2.md)。

## 3　哪些实验可以用于下一轮

| 条件 | WiSig | LoRa | 适用范围 |
|---|---:|---:|---|
| [PGT2 全量三识别器](file:///E:/type10-7/automation_reports/CV-SincNet/20261223-phase1-pgt2-paper-wisig-lora-m20-r01/report.md) | 79.614% | 77.658% | WiSig 旧窗跨接收机、LoRa 原生已对齐。单列历史结果 |
| [同一补偿输入，直接 PAMF](file:///E:/type10-7/automation_reports/CV-SincNet/20261228-phase1-wisig-crop24-cde-m3-r01/report.md) | 72.978% | — | WiSig 跨接收机 126,000 包 × 六景，三识别器 |
| [同一补偿输入，旧 PGT2](file:///E:/type10-7/automation_reports/CV-SincNet/20261228-phase1-wisig-crop24-cde-m3-r01/report.md) | 71.832% | — | 说明旧权重与新输入组合需要单独验证 |
| [补偿窗重训 PGT2 E](file:///E:/type10-7/automation_reports/CV-SincNet/20261228-phase1-wisig-crop24-cde-m3-r01/report.md) | **80.613%** | — | 相对同窗直接识别提高 7.635 个百分点。旧窗教师仅为这一版的历史训练条件 |
| [补偿窗删除初估前端 F](file:///E:/type10-7/automation_reports/CV-SincNet/20261228-phase1-wisig-crop24-noalign-s2026122201-r01/report.md) | 75.927% | — | 低仰角城区相对 E 下降 11.352 个百分点。删的是整个前端 |

新一轮统一用补偿后的接收信号。WiSig 从 280 点取 [24,280)，LoRa Full 从 8,216 点取 [24,8216)，保留长度分别为 256、8,192 点。当前预生成训练对已完成裁窗。两侧读取时剩余公共移位均为 0。旧窗权重与数字保留来源，新教师的实际输入、监督目标、缓存、评测、下游交接均需与新口径匹配。

[SCALR R97 配对实验](file:///E:/type10-7/automation_reports/CV-SincNet/20261228-phase2-scalr-r88-pagr-dual-wisig-s2026092701-r97/report.md)提示了另一个问题。在补偿后的两台闭集接收机上，仅恢复 PAMF 路径使 R88 旧类召回从 85.68% 到 86.73%，新类从 76.68% 到 75.32%。双路联合得到 86.70% 和 76.12%。因此本轮须拆分教师偏向、恢复损伤和分类竞争。OSR 优先比较同一未知误收风险下已知身份的正确接收率。新增类若误判为旧类，即使被放行也不算收益。

## 4　交给下一轮的研究问题

1. 让不同设备通过同一传播，检验条件码是否可互换，同时保留每包不同的修正量。
2. 同时测试有标签 TX 正向保护、传播码反 TX 和采集 RX 对抗，分别检查设备偏向与信道可预测性。区分采集 RX 和模拟星上接收机。
3. 对比跨信道一致性、干净局部关系与微扰保真，记录原本正确样本受损情况。控制已见六类或十类分类器的直接与继承影响。
4. 固定源端入选规则，双侧独立完成七景。再把匹配的冻结恢复器交给 SCALR 和 OSR 分别联测。目标查询与成绩不回流拟合。
