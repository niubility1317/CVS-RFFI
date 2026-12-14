# PAWR-Net 实验与结果索引

本表收录当前研究工作树中有独立登记的 PAWR-Net 运行。运行状态来自各目录最后一条事件。技术重试、源域回放和独立复验保留各自条目。摘录用于帮助定位，每份原报告都有对应数据口径，含样本、基线、覆盖率和逐包结果。

本次检索找到 138 个登记运行，其中 138 个附报告。正式报告、源 V 真值和源 U 伪类别诊断的证据口径见[综合评审](PAWR_RECOVERY_ALGORITHM_REVIEW_20261212.md)。

| 实验 | 方案 | 登记状态 | 原报告与摘录 |
|---|---|---|---|
| 1171–r01 | PAWR-Net 同域蒸馏与结构化剪枝 | FAILED |  [原报告](../automation_reports/CV-SincNet/20261210-phase1-pawr-structured-distill-lora-wisig-s2026121171-r01/report.md) |
| 1171–r02 | PAWR-Net 首轮同域蒸馏与结构化剪枝 | ANALYZED |  [原报告](../automation_reports/CV-SincNet/20261210-phase1-pawr-structured-distill-lora-wisig-s2026121171-r02/report.md) |
| 1183–r01 | PAWR-Net 保留信道算子的 DURA 先验裁剪 | ANALYZED | WiSig D4、D3 相对定版分别少判对 120、135 次。 [原报告](../automation_reports/CV-SincNet/20261210-phase1-pawr-physical-prior-lora-wisig-s2026121183-r01/report.md) |
| 1193–r01 | PAWR-Net 主分支保真与动作蒸馏 | ANALYZED | WiSig 原 DURA、定版、前轮紧凑版分别判对 10,137、10,139、10,135。 [原报告](../automation_reports/CV-SincNet/20261210-phase1-pawr-action-distill-lora-wisig-s2026121193-r01/report.md) |
| 1207–r01 | PAWR-Net 剂量饱和定向修复 | FAILED |  [原报告](../automation_reports/CV-SincNet/20261210-phase1-pawr-ordinal-dose-lora-wisig-s2026121207-r01/report.md) |
| 1207–r02 | PAWR-Net 剂量饱和定向修复 | FAILED |  [原报告](../automation_reports/CV-SincNet/20261210-phase1-pawr-ordinal-dose-lora-wisig-s2026121207-r02/report.md) |
| 1207–r03 | PAWR-Net 动作蒸馏的剂量饱和修复 | ANALYZED | 同覆盖下降低高档剂量后净多判对 5 次。 [原报告](../automation_reports/CV-SincNet/20261210-phase1-pawr-ordinal-dose-lora-wisig-s2026121207-r03/report.md) |
| 1217–r01 | PAWR-Net 配对 clean 波形排序诊断 | ANALYZED |  [原报告](../automation_reports/CV-SincNet/20261211-diagnostic-pawr-paired-waveform-choice-lora-wisig-s2026121217-r01/report.md) |
| 1217–r01 | PAWR-Net 无固定主分支的逐包恢复选择 | PARTIAL |  [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-packet-branch-selector-lora-wisig-s2026121217-r01/report.md) |
| 1217–r02 | PAWR-Net 无预设主分支的逐包恢复选择 | ANALYZED |  [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-packet-branch-selector-lora-wisig-s2026121217-r02/report.md) |
| 1241–r01 | PAWR-Net 同域识别保真与共同候选验证 | PARTIAL |  [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-identity-routing-lora-wisig-s2026121241-r01/report.md) |
| 1241–r02 | PAWR-Net 无固定主分支实验 | ANALYZED | 同域保真监督大幅减少了上轮误切换。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-identity-routing-lora-wisig-s2026121241-r02/report.md) |
| 1261–r01 | PAWR-Net 逐包学习纠错收益与误修正风险 | PARTIAL |  [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-benefit-risk-lora-wisig-s2026121261-r01/report.md) |
| 1261–r02 | PAWR-Net 逐包纠错收益与误修正风险 | ANALYZED | 阈值在校准包上取纠错数减 1.25 倍翻错数最大的正值，限制受扰采纳比例不超过 10%，要求至少纠正两次且无 clean 教师标签翻错。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-benefit-risk-lora-wisig-s2026121261-r02/report.md) |
| 1281–r01 | PAWR-Net 局部窗口对齐和候选上限 | ANALYZED | 增量的 95% 区间依次为 +0.44 至 +1.28、+0.17 至 +0.78、+1.17 至 +2.28、+1.33 至 +2.61 个百分点。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-local-alignment-oracle-lora-wisig-s2026121281-r01/report.md) |
| 1289–r01 | PAWR-Net 局部对齐候选的逐包选择 | ANALYZED | 风险版估计纠错、持平、翻错的概率，以纠错概率减 1.25 倍翻错概率作效用。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-local-selector-lora-wisig-s2026121289-r01/report.md) |
| 1301–r01 | PAWR-Net 一致性诊断与零采纳复现 | ANALYZED | 旧风险头的效用为纠错概率减 1.25 倍翻错概率。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-consistency-audit-lora-wisig-s2026121301-r01/report.md) |
| 1309–r01 | PAWR-Net 单候选选择与扩大源域校准 | ANALYZED | 扩大源 U 后，WiSig 的一致性与一致性排序分别有 3、2 个满足受扰覆盖上限、至少两次伪纠错且 clean 无伪翻错的阈值，LoRa 有 110、111 个。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-consistency-focused-lora-wisig-s2026121309-r01/report.md) |
| 1309–r01 | PAWR-Net 一致性选择头独立训练 | ANALYZED | 条件方向训练中纠错权重为 4，推理从该条件 logits 扣回 log(4)。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-consistency-selector-lora-wisig-s2026121309-r01/report.md) |
| 1341–r01 | PAWR-Net 多候选逐包反事实 | ANALYZED | 排序仅找到了 WiSig 31.8%、LoRa 27.2% 的可用纠错。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-ranking-adoption-audit-lora-wisig-s2026121341-r01/report.md) |
| 1349–r01 | PAWR-Net 候选排序与采纳分离 | ANALYZED | 实际效用是纠错概率减 1.5 倍翻错概率。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-ranking-adoption-split-lora-wisig-s2026121349-r01/report.md) |
| 1369–r01 | PAWR-Net 参考错误条件化采纳 | ANALYZED | LoRa 旧采纳名义 1% 修改 575 个 clean 包，判对 581/600，相比主基线少 12 条。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-opportunity-adoption-lora-wisig-s2026121369-r01/report.md) |
| 1381–r01 | PAWR-Net 短名单复选与条件化采纳 | ANALYZED | 五名保护复选的 WiSig 实际采纳 198 次，相对 IQ 参考纠回 8 次、翻错 4 次。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-relative-shortlist-lora-wisig-s2026121381-r01/report.md) |
| 1393–r01 | 0.3% 局部等剂量的两支互补检验 | ANALYZED | 另一支正向幅度较反向多对 16 次，两个面板分别 +6、+10，配对 95% 区间为 +0.083 至 +0.806 个百分点。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-dual-path-equal-dose-lora-wisig-s2026121393-r01/report.md) |
| 1401–r01 | 0.3% 等剂量双候选的排序与采纳 | ANALYZED | 前 20% 固定实际覆盖范围内，学习选择新增纠错最多 1 次。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-equal-dose-policy-lora-wisig-s2026121401-r01/report.md) |
| 1417–r01 | DURA 和实增益中间修正的有符号剂量响应 | REPLACED |  [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-stage-dose-source-u-lora-wisig-s2026121417-r01/report.md) |
| 1417–r02 | DURA 和实增益中间修正的有符号剂量响应 | ANALYZED | 下表为保持冻结本侧分类器的 clean 伪类别的净纠错，三个数字按 0.15%／0.3%／0.6% 给出。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-stage-dose-source-u-lora-wisig-s2026121417-r02/report.md) |
| 1427–r01 | 窗口级连续边界监督的双支恢复 | ANALYZED | 上一轮等剂量选择复验表明，0.3% 的硬纠错标签在 WiSig 中极少。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-window-margin-lora-wisig-s2026121427-r01/report.md) |
| 1433–r01 | 同剂量的接收、供体与联合修正方向诊断 | ANALYZED | 以下为冻结 clean 伪类别的净纠错，按 0.3%／0.6%／1.2% 给出。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-clean-projection-lora-wisig-s2026121433-r01/report.md) |
| 1441–r01 | 按身份边界探测同剂量双支修正方向 | ANALYZED | 三臂在共用等量窗口选 0.3%、0.6%、1.2% 的预定剂量，核验真实 I/Q 写回后记录纠错和翻错。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-identity-direction-lora-wisig-s2026121441-r01/report.md) |
| 1453–r01 | 仅输入 IQ 的分组身份边界响应训练 | ANALYZED | 写回全部支持窗时，clean 纠回 1、翻错 3。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-iq-group-response-lora-wisig-s2026121453-r01/report.md) |
| 1467–r01 | 采样点级 IQ 的双支响应预测 | ANALYZED | 相对同支持接收方向净 +1，相对仅另一支方向持平。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-sample-response-lora-wisig-s2026121467-r01/report.md) |
| 1473–r01 | WiSig 逐采样点响应模型的独立源域验证 | ANALYZED | 联合方向实际写回 17,990 次受扰和 3,000 个 clean IQ，和原 DURA v1.0 的配对纠错／翻错为 39／37，对定版 PAWR-Net 为 47／37，95% 配对区间分别为 −0.089 至 +0.108 百分点、−0.050 至 +0.161 百分点。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-sample-wisig-source-v-s2026121473-r01/report.md) |
| 1481–r01 | 冻结方向之后独立学习采纳 | ANALYZED | 分组方向源 U 检查的 LoRa 方向回归 0.6% 纠回 16 次、翻错 13 次，但按 clean 响应幅度阈值，实际受扰包全拒绝。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-dedicated-adoption-lora-wisig-s2026121481-r01/report.md) |
| 1493–r01 | PAWR-Net 按采集分组的方向训练 | ANALYZED | LoRa 的组均值在 20% 写回时为 6／0，对正式原生实增益、定版 PAWR-Net 分别净增 6、1，同时丢失 4 条 clean 正确。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-robust-direction-lora-wisig-s2026121493-r01/report.md) |
| 1501–r01 | PAWR-Net 去除重复方向后的候选排序 | ANALYZED | 固定采用该独立成分为 9 次纠回、5 次翻错，单靠去重未给出保护头的收益。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-unique-donor-lora-wisig-s2026121501-r01/report.md) |
| 1513–r01 | PAWR-Net 冻结排序后的独立采纳实验 | ANALYZED | 按公式“预计纠回减去 2.5 倍预计翻错”比较，同时结合短剂量的识别间隔变化训练。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-frozen-adoption-lora-wisig-s2026121513-r01/report.md) |
| 1513–r02 | PAWR-Net 冻结排序后采纳 · WiSig 技术重跑 | ANALYZED | 5% 固定校准阈值下，冻结排序分数实际写回 110 次，纠回 1 次、翻错 0 次，较两主基线各多 2 条。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-frozen-adoption-wisig-s2026121513-r02/report.md) |
| 1521–r01 | PAWR-Net 冻结保护排序的独立源 V 复验 | ANALYZED | WiSig 两份面板较原 DURA v1.0 各净增 7、11 条，较定版 PAWR-Net 各增 9、10 条。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-frozen-adoption-source-v-s2026121521-r01/report.md) |
| 1531–r01 | PAWR-Net 对称参考与留窗信道修正 | ANALYZED | 对冻结结果追加分解发现，LoRa 的自动参考在 5,400 次受扰判定中有 47 次用 DURA 输出，纠回 3 次、翻错 9 次，这些包均未另行写回。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-crossfit-reference-lora-wisig-s2026121531-r01/report.md) |
| 1547–r01 | PAWR-Net 同包参考切换反事实 | ANALYZED | 训练 3,600 次可比观测中，直接换到另一参考的纠回／翻错为 WiSig 38／1,081、LoRa 86／407。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-paired-reference-switch-lora-wisig-s2026121547-r01/report.md) |
| 1561–r01 | PAWR-Net 受约束的供体方向融合 | ANALYZED | LoRa 在相同的 900 次实际写回下，两折一致性融合保留原供体的 6 次纠回，并将翻错从 9 降到 5。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-donor-fusion-lora-wisig-s2026121561-r01/report.md) |
| 1567–r01 | PAWR-Net 同剂量总量的窗口分配反事实 | ANALYZED | 下表使用同一批 360 次真实写回，纠回／翻错相对原 IQ 自选参考。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-donor-dose-profile-lora-wisig-s2026121567-r01/report.md) |
| 1579–r01 | PAWR-Net 实增益创新接入 DURA 共轭梯度更新 | ANALYZED | WiSig 原 DURA v1.0、定版 PAWR-Net、上一版保护采纳分别判对 1,687、1,687、1,689 条受扰观测。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-donor-cg-lora-wisig-s2026121579-r01/report.md) |
| 1589–r01 | PAWR-Net 逐包纠错机会与方向排序 | ANALYZED | WiSig 原 DURA v1.0、定版 PAWR-Net、上一版保护策略分别判对 1,702、1,700、1,704 条。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-packet-opportunity-lora-wisig-s2026121589-r01/report.md) |
| 1601–r01 | PAWR-Net 两支创新联合求解 | ANALYZED | WiSig 单支 DURA 判对 1,708 条，实增益判对 860 条，定版 PAWR-Net 判对 1,715 条。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-symmetric-innovation-lora-wisig-s2026121601-r01/report.md) |
| 1613–r01 | PAWR-Net 分支独立的互补残差训练 | ANALYZED | WiSig 原 DURA v1.0 判对 1,715 条，定版 PAWR-Net 判对 1,717 条。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-branch-residual-lora-wisig-s2026121613-r01/report.md) |
| 1613–r02 | PAWR-Net 互补残差训练的 LoRa 单侧恢复 | ANALYZED |  [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-branch-residual-lora-wisig-s2026121613-r02/report.md) |
| 1627–r01 | PAWR-Net 按另一支修正后的识别余量训练局部方向 | ANALYZED | WiSig 原 DURA v1.0 和定版 PAWR-Net 分别判对 1,715、1,717 条受扰观测。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-guided-branch-lora-wisig-s2026121627-r01/report.md) |
| 1639–r01 | PAWR-Net 同剂量配比学习与采纳分离 | ANALYZED | WiSig 原 DURA v1.0、定版 PAWR-Net 与上一版保护策略分别判对 1,703、1,703、1,703 条受扰观测。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-ratio-fusion-lora-wisig-s2026121639-r01/report.md) |
| 1643–r01 | PAWR-Net 分窗修正与同窗混合对照 | ANALYZED | WiSig 原 DURA v1.0 判对 1,715/1,800，定版 PAWR-Net 判对 1,714/1,800。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-window-allocation-lora-wisig-s2026121643-r01/report.md) |
| 1653–r01 | PAWR-Net 分窗融合与独立采纳 | ANALYZED |  [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-window-policy-lora-wisig-s2026121653-r01/report.md) |
| 1663–r01 | PAWR-Net 双边际排序和连续分窗候选 | ANALYZED | 连续配比及幅相分工为 LoRa 扩大了真实候选空间，未给 WiSig 增加可纠错观测。 [原报告](../automation_reports/CV-SincNet/20261211-phase1-pawr-marginal-fusion-lora-wisig-s2026121663-r01/report.md) |
| 1673–r01 | PAWR-Net 两支中间阶段修正对照 | ANALYZED | 双早步固定阈值在两个独立物理组分别较原 DURA v1.0 多判对 4 条和 3 条，两个新独占纠错均进入写回。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-stage-transport-lora-wisig-s2026121673-r01/report.md) |
| 1681–r01 | PAWR-Net 阶段选择和 clean 参考保护 | ANALYZED | 两侧尚未通过同一读出的稳定性与独立复验，正式七景未启动。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-stage-selector-lora-wisig-s2026121681-r01/report.md) |
| 1683–r01 | WiSig 已曝光源域的 clean 参考定点复验 | ANALYZED |  [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-stage-reference-wisig-s2026121683-r01/report.md) |
| 1693–r01 | PAWR-Net 同包融合切换训练 | ANALYZED | LoRa 在相同 50% 写回条件下获得了本轮学习切换的正增量，两项单支消融均为正。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-stage-advantage-lora-wisig-s2026121693-r01/report.md) |
| 1701–r01 | PAWR-Net 同方向同覆盖的剂量反事实 | ANALYZED | 三档的候选纠错上限依次为 3、4、7。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-stage-dose-audit-lora-wisig-s2026121701-r01/report.md) |
| 1713–r01 | PAWR-Net 方向与分档剂量的联合学习 | ANALYZED | 训练损失包括相对 0.6% 按残余分窗的改对和翻错、识别 margin 差、相邻剂量的 margin 增量、移除任一分支的 margin 差、跨窗对齐后的波形收益，以及同包不同候选的成对排序损失。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-stage-dose-policy-lora-wisig-s2026121713-r01/report.md) |
| 1723–r01 | PAWR-Net 分支内部恢复改进 | ANALYZED | 在这次同剂量比较中，直接改善整段波形拟合没有带来稳定的识别收益，WiSig 的候选纠错空间也未扩大。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-native-branch-refine-lora-wisig-s2026121723-r01/report.md) |
| 1733–r01 | PAWR-Net 局部修正方向训练与融合 | ANALYZED | 在 WiSig，靠跨窗残差选方向时，同剂量消融出现两个分支均有贡献的观测。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-local-direction-refine-lora-wisig-s2026121733-r01/report.md) |
| 1743–r01 | PAWR-Net 跨窗响应引导的连续双支融合 | ANALYZED | 原 DURA v1.0 判对 1,714/1,800，定版 PAWR-Net 判对 1,713/1,800。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-window-mixture-lora-wisig-s2026121743-r01/report.md) |
| 1753–r01 | PAWR-Net 分窗与连续融合的逐包取舍 | ANALYZED | 分窗在固定 50% 档的 872 条写回中较两个基线分别净少 1、2 条。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-residual-route-lora-wisig-s2026121753-r01/report.md) |
| 1763–r01 | PAWR-Net 附加噪声与信道形变的独立修正 | ANALYZED | 把源配对扰动拆开训练后，两个数据集的实际候选集合都覆盖了更多错包。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-component-transfer-lora-wisig-s2026121763-r01/report.md) |
| 1773–r01 | PAWR-Net 等剂量局部转向与分支细化 | ANALYZED | 相同外层写回和剂量下，两个数据集均观察到原分窗及部分改进方法同时优于各自纯支路消融。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-anchored-turn-lora-wisig-s2026121773-r01/report.md) |
| 1783–r01 | PAWR-Net 配对形状约束与双支原生更新 | ANALYZED | LoRa 在历史源域回放中确立了上下文版 A 的双内核收益，两支的真实写回方向各有用。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-paired-geometry-lora-wisig-s2026121783-r01/report.md) |
| 1793–r01 | PAWR-Net 分支端点坐标与共享参考对齐 | ANALYZED | 直接 A 复用同侧 1783 内核，在相同结构下让两侧相对各自两条基线均有正的总体结果。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-endpoint-transport-lora-wisig-s2026121793-r01/report.md) |
| 1803–r01 | PAWR-Net 分支效用学习与连续融合 | ANALYZED | 配对波形或形状相对改善作为连续融合的唯一监督，不能稳定转成双支识别收益。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-branch-utility-lora-wisig-s2026121803-r01/report.md) |
| 1813–r01 | PAWR-Net 同剂量双支边际监督与采纳 | ANALYZED | 用冻结识别头的反事实训练后，WiSig 与 LoRa 的双支边际排序在固定 50% 阈值下均相对两条主基线总体为正，移除任一支均有净损失。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-branch-marginal-lora-wisig-s2026121813-r01/report.md) |
| 1823–r01 | PAWR-Net 同剂量局部替换与分支反事实 | ANALYZED | 固定局部新内核比整包启用更能保留 LoRa 的双支益处。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-local-patch-lora-wisig-s2026121823-r01/report.md) |
| 1833–r01 | PAWR-Net 幅相分工与同包多扰动训练 | ANALYZED | 等切换数下，同包多扰动监督在 LoRa 将相对直接 A 的结果由 2 改对、1 翻错改善到 3 改对、0 翻错。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-axis-repeat-lora-wisig-s2026121833-r01/report.md) |
| 1843–r01 | PAWR-Net 跨窗恢复与独立采纳 | ANALYZED | 两侧均未出现这批新增跨窗模块带来的独有纠错。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-cross-window-lora-wisig-s2026121843-r01/report.md) |
| 1853–r01 | PAWR-Net 回波与带内幅度分开拟合 | ANALYZED | 配对目标分开训练后，LoRa 的首段联合候选在固定 20% 阈值显示两条新模块各自有正边际，相对直接 A 净多判对 1 条。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-paired-targets-lora-wisig-s2026121853-r01/report.md) |
| 1863–r01 | PAWR-Net 晚步测量加权与独立参考保护 | ANALYZED | 晚步测量精度在 LoRa 提供了少量联合独占纠错，并在 WiSig 取得相对同批直接 A 的正边际。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-weighted-measurement-lora-wisig-s2026121863-r01/report.md) |
| 1873–r01 | PAWR-Net 源域实验 1873 · 干扰估计与 DURA 反演 | ANALYZED | 自适应晚步联合在 WiSig、LoRa 的固定 50% 阈值上分别较原生基线净增 3、6 条，较各自定版 PAWR-Net 净增 4、6 条。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-conditional-measurement-lora-wisig-s2026121873-r01/report.md) |
| 1883–r01 | PAWR-Net 源域实验 1883 · 在最终输出坐标训练两支修正 | ANALYZED | 在最终参考上拟合两支的波形修正，没有让两侧识别稳定受益。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-physical-response-lora-wisig-s2026121883-r01/report.md) |
| 1893–r01 | PAWR-Net 源域实验 1893 · 在重新估计信道前融合干扰 | ANALYZED | WiSig 首批低覆盖半量重估相对原 DURA、定版 PAWR-Net 为 +7、+8，LoRa 同一规则相对正式原生实增益、定版为 −9、−9。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-upstream-consensus-lora-wisig-s2026121893-r01/report.md) |
| 1903–r01 | PAWR-Net 冻结 WiSig 复验首次执行记录 | FAILED |  [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-upstream-repeat-wisig-s2026121903-r01/report.md) |
| 1903–r02 | PAWR-Net 前置融合 · WiSig 冻结复验 | ANALYZED | 额外四组不支持前置减扰的首次正收益。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-upstream-repeat-wisig-s2026121903-r02/report.md) |
| 1913–r01 | PAWR-Net 源域实验 1913 · 两支独有分量与识别翻错 | ANALYZED | 正交分解在 LoRa 改善了加性扰动估计，但两侧的实际恢复识别均未超过对应原生基线和定版 PAWR-Net。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-orthogonal-evidence-lora-wisig-s2026121913-r01/report.md) |
| 1923–r01 | PAWR-Net 1923 · 重建三种完整恢复器 | PARTIAL | LoRa 新三支产生了新增可纠正观测，第三支提供 40 条旧两支和其他新分支都遗漏的机会。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-native-rebuild-lora-wisig-s2026121923-r01/report.md) |
| 1923–r02 | PAWR-Net 1923 · 三支完整恢复器的 WiSig 六组回放 | ANALYZED | 这批独立训练的三条新支路都未超过原 DURA 或定版 PAWR-Net。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-native-rebuild-wisig-s2026121923-r02/report.md) |
| 1933–r01 | PAWR-Net 1933 · 在配对 clean 的时间坐标上训练整包恢复 | ANALYZED | 两侧所有 8 组回放中，新三支正确集合都比原有两支扩大。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-timing-recovery-lora-wisig-s2026121933-r01/report.md) |
| 1943–r01 | PAWR-Net 1943　两支局部修正与微扰传递 | ANALYZED | 跨窗方案在 WiSig 六组的 5,400 条受扰判定上，较原 DURA 多 7 条、较定版多 12 条。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-weak-transfer-lora-wisig-s2026121943-r01/report.md) |
| 1953–r01 | PAWR-Net 1953　同剂量联合训练与局部正交修正 | ANALYZED | 让两条分支在实内积下正交，有时能提高单支消融贡献，但仍未得到兼顾原生、定版和两支贡献的稳定方案。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-rotated-basis-lora-wisig-s2026121953-r01/report.md) |
| 1963–r01 | PAWR-Net 1963　跨窗修正的冻结复验 | ANALYZED | 两侧撤掉任意一条完整路径都会损失同包保持数，但新增修正还没有同时稳定超过两条基线。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-peer-repeat-lora-wisig-s2026121963-r01/report.md) |
| 1973–r01 | PAWR-Net 1973　分组校准与两支微扰损失的交叉对照 | ANALYZED | 组内均衡使部分阈值的实际覆盖更接近校准目标。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-balanced-peer-lora-wisig-s2026121973-r01/report.md) |
| 1983–r01 | PAWR-Net 1983　修正方向与实际分量剂量的配对对照 | ANALYZED | 原门控、两支微扰的主对照中，WiSig 把联合修正调到单支分量大小后，相对原 0.6% 净少 1 条，LoRa 净多 2 条。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-dose-reversal-lora-wisig-s2026121983-r01/report.md) |
| 1993–r01 | PAWR-Net 1993　锁定修正方法后换包复验 | ANALYZED | 锁定方案换包以后，WiSig 相对原 DURA 多保持 3 条、相对定版多 6 条，LoRa 相对正式原生实增益少保持 14 条、相对定版少 13 条。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-frozen-components-lora-wisig-s2026121993-r01/report.md) |
| 2003–r01 | PAWR-Net 2003 第一轮　两侧各自训练时域与频域修正网络 | PARTIAL | 仅完成两个数据集各自的分支训练，尚无收益估计、校准或留出成绩。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-separate-utilities-lora-wisig-s2026122003-r01/report.md) |
| 2003–r02 | PAWR-Net 2003　时域与频域分支改造及逐包收益拆分 | ANALYZED | WiSig 主方案较原 DURA v1.0 多保持 9 条，LoRa 较正式原生实增益少保持 14 条，未通过两侧稳定增益条件。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-separate-utilities-lora-wisig-s2026122003-r02/report.md) |
| 2013–r01 | PAWR-Net 2013　将两支实际叠加和逐支撤除写入波形训练 | ANALYZED | 撤支约束版在 WiSig 较原 DURA v1.0 多保持 16 条，在 LoRa 较正式原生实增益少保持 7 条。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-joint-waveform-lora-wisig-s2026122013-r01/report.md) |
| 2023–r01 | PAWR-Net 2023　同包重复扰动与三条独立波形路径 | ANALYZED | 2023 的主方案在 WiSig 比原 DURA v1.0 多保持 15 条，在 LoRa 比正式原生实增益少保持 9 条。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-frame-transfer-lora-wisig-s2026122023-r01/report.md) |
| 2033–r01 | PAWR-Net 2033　相同修正能量下的正反方向与幅度保护 | ANALYZED | 条件选择使两域的两条独立支路在前后半批均获得正增量，组合结果仍未在两侧同时跨过原生和定版基线。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-signed-frames-lora-wisig-s2026122033-r01/report.md) |
| 2043–r01 | PAWR-Net 2043　保留参考方向并提取另一支的独立幅度分量 | ANALYZED | 2043 的 1.2% 正交补充在 WiSig 较原 DURA v1.0 多保持 22 条，在 LoRa 较正式原生实增益少保持 18 条。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-complementary-envelope-lora-wisig-s2026122043-r01/report.md) |
| 2053–r01 | PAWR-Net 2053　先应用另一支修正，再估计本支剩余响应 | ANALYZED | 优先保留混合参考加固定复数 0.3% 作为对照。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-conditional-response-lora-wisig-s2026122053-r01/report.md) |
| 2063–r01 | PAWR-Net 2063　同包两次扰动下的分项效用学习 | ANALYZED | 主要损失来自整包比较。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-effect-learning-lora-wisig-s2026122063-r01/report.md) |
| 2073–r01 | PAWR-Net 2073　重训两支复数修正算子并控制 clean 相关分量 | ANALYZED | 舍弃全量消除与 clean 相关分量的做法。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-protected-operators-lora-wisig-s2026122073-r01/report.md) |
| 2083–r01 | PAWR-Net 2083　在共同参考上重训两支波形估计 | ANALYZED | 撤支和新增信息需要分别衡量。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-nested-response-lora-wisig-s2026122083-r01/report.md) |
| 2093–r01 | PAWR-Net 2093　单独测量另一支在同剂量下的修正作用 | ANALYZED | 固定正向新增量使两侧都有损失。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-innovation-tilt-lora-wisig-s2026122093-r01/report.md) |
| 2103–r01 | PAWR-Net 2103　锁定负向四分之一后的异包复验 | ANALYZED | 预先锁定的 −0.25 未在换包后复现两侧净收益。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-tilt-replication-lora-wisig-s2026122103-r01/report.md) |
| 2113–r01 | PAWR-Net 2113　比较同包重复扰动下两支的最低效用 | ANALYZED | 最低效用模型比原混合比较器少犯了部分换参考错误。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-repeated-risk-lora-wisig-s2026122113-r01/report.md) |
| 2123–r01 | PAWR-Net 2123　在已有复数更新上学习逐窗有符号方向 | ANALYZED | 条件预测学到了波形方向，两条路径的新增量在合成时仍会相互抵消。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-tangent-residual-lora-wisig-s2026122123-r01/report.md) |
| 2133–r01 | PAWR-Net 2133　分开估计时延、包络与慢变相位 | ANALYZED | LoRa 出现三条分量都有净贡献的局部证据。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-separated-fields-lora-wisig-s2026122133-r01/report.md) |
| 2143–r01 | PAWR-Net 2143　用同剂量边际收益选择方向与强度 | ANALYZED | 在 WiSig 上，改变类别保持状态的训练和回放事件都很少。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-directional-dose-lora-wisig-s2026122143-r01/report.md) |
| 2153–r01 | PAWR-Net 2153　保留参考支已有修正，另一支只估计剩余量 | ANALYZED | 补充支在 LoRa 上提供了可测的改善。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-residual-roles-lora-wisig-s2026122153-r01/report.md) |
| 2163–r01 | PAWR-Net 2163　用连续教师分数估计修正的边际效用 | ANALYZED | 连续分数没有解决双支效用不一致的问题。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-continuous-margins-lora-wisig-s2026122163-r01/report.md) |
| 2173–r01 | PAWR-Net 2173　两折交叉拟合与按频带收缩 | ANALYZED | WiSig 有限的正收益集中在城区。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-crossfit-fields-lora-wisig-s2026122173-r01/report.md) |
| 2183–r01 | PAWR-Net 2183　包内相关与包络统计量的逆向恢复 | ANALYZED | LoRa 两支的单独改进没有在联合输出上保住。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-moment-inversion-lora-wisig-s2026122183-r01/report.md) |
| 2193–r01 | PAWR-Net 2193　四向相位响应与参考偏差校正 | ANALYZED | 参考重估改善了 WiSig，未能改善 LoRa。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-phase-cycle-lora-wisig-s2026122193-r01/report.md) |
| 2203–r01 | PAWR-Net 2203　时域与频带两种修正在同一参考上的联合使用 | ANALYZED | 主方案在 WiSig 三次均增加，LoRa 第三次仍少 1 条。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-coupled-operators-lora-wisig-s2026122203-r01/report.md) |
| 2213–r01 | PAWR-Net 2213　逐包参考与补充方向的符号干预 | ANALYZED | 角色决定的反向修正有明显的域间差异。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-role-contrast-lora-wisig-s2026122213-r01/report.md) |
| 2223–r01 | PAWR-Net 2223　时域与频带的独立剂量、联合求解及条件估量 | ANALYZED | 时域与频带 B 相对原生在 WiSig 多 6 条，在 LoRa 多 1 条。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-dose-equations-lora-wisig-s2026122223-r01/report.md) |
| 2233–r01 | PAWR-Net 2233　相位与包络的独立剂量、联合求解及条件估量 | ANALYZED | 相位与包络 B 在 WiSig 比原 DURA v1.0 多 9 条，比定版多 16 条。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-orthogonal-dose-lora-wisig-s2026122233-r01/report.md) |
| 2243–r01 | PAWR-Net 2243　保留参考、撤去基础波形的冻结复验 | ANALYZED | 相位与包络 A 撤基础版在新扰动的 WiSig 较原 DURA v1.0 多保持 3 条，较定版多 9 条。 [原报告](../automation_reports/CV-SincNet/20261212-phase1-pawr-base-withdrawal-lora-wisig-s2026122243-r01/report.md) |
| 2253–r01 | PAWR-Net 2253　公共分量分离、形状监督与分支边际训练 | ANALYZED | 三版都未达到两侧稳定正收益。 [原报告](../automation_reports/CV-SincNet/20261213-phase1-pawr-orthogonal-shape-lora-wisig-s2026122253-r01/report.md) |
| 2263–r01 | PAWR-Net 2263　四个分量的有符号干预决策 | ANALYZED | V4 在 LoRa 新扰动给出了较清晰的两支互补证据。 [原报告](../automation_reports/CV-SincNet/20261213-phase1-pawr-signed-response-lora-wisig-s2026122263-r01/report.md) |
| 2273–r01 | PAWR-Net 2273　大幅度训练探测对目标剂量的方向迁移 | ANALYZED | WiSig 保持原参考、只换符号或取舍单支，即使事后逐条选最优也只有 3,652 条，较定版还少 1 条。 [原报告](../automation_reports/CV-SincNet/20261213-phase1-pawr-probe-transfer-lora-wisig-s2026122273-r01/report.md) |
| 2283–r01 | PAWR-Net 2283　缺少反向噪声分解模块 | FAILED |  [原报告](../automation_reports/CV-SincNet/20261213-phase1-pawr-output-reversal-lora-wisig-s2026122283-r01/report.md) |
| 2283–r02 | PAWR-Net 2283　命令行路径类型冲突 | FAILED |  [原报告](../automation_reports/CV-SincNet/20261213-phase1-pawr-output-reversal-lora-wisig-s2026122283-r02/report.md) |
| 2283–r03 | PAWR-Net 2283　用反向噪声分开训练两支的输出修正 | ANALYZED | WiSig 的 V7 在原扰动较原 DURA 多 7 条、较定版多 8 条。 [原报告](../automation_reports/CV-SincNet/20261213-phase1-pawr-output-reversal-lora-wisig-s2026122283-r03/report.md) |
| 2293–r01 | PAWR-Net 2293　整包投影、抑制重复与局部相位监督 | ANALYZED | 完整包径向修正与局部形状分开后，WiSig 的 clean 保持恢复到 450/450。 [原报告](../automation_reports/CV-SincNet/20261213-phase1-pawr-packet-projection-lora-wisig-s2026122293-r01/report.md) |
| 2303–r01 | PAWR-Net 2303　分段正负干预与同剂量决策 | ANALYZED | 在 LoRa 的 2,700 条新增扰动中，V14 较正式原生实增益多 6 条、较定版多 4 条，对原生三次为 +1／+3／+2，对定版为 +1／+1／+2。 [原报告](../automation_reports/CV-SincNet/20261213-phase1-pawr-coded-segments-lora-wisig-s2026122303-r01/report.md) |
| 2313–r01 | PAWR-Net 2313　V14 的方向、位置与剂量分离对照 | ANALYZED | 两侧均逐条复现原决策。 [原报告](../automation_reports/CV-SincNet/20261213-phase1-pawr-sign-location-lora-wisig-s2026122313-r01/report.md) |
| 2323–r01 | PAWR-Net 2323　分别学习两支内部的修正方向和逐包幅度 | ANALYZED | V17 在四组回放均有正的分支边际贡献。 [原报告](../automation_reports/CV-SincNet/20261213-phase1-pawr-private-directions-lora-wisig-s2026122323-r01/report.md) |
| 2333–r01 | PAWR-Net 2333 首份登记 | REPLACED |  [原报告](../automation_reports/CV-SincNet/20261213-phase1-pawr-branch-bending-lora-wisig-s2026122333-r01/report.md) |
| 2333–r02 | PAWR-Net 2333　固定剂量下的分支内部波形调整 | ANALYZED | V21 在归档两侧均与 V17 保持总数相同。 [原报告](../automation_reports/CV-SincNet/20261213-phase1-pawr-branch-bending-lora-wisig-s2026122333-r02/report.md) |
| 2343–r01 | PAWR-Net 2343　按包估计两支合用的收益和损伤 | ANALYZED | V23 在 LoRa 两批均较 V17 新引入 12 条损伤，并各丢失 8 条旧挽回。 [原报告](../automation_reports/CV-SincNet/20261213-phase1-pawr-factorial-risk-lora-wisig-s2026122343-r01/report.md) |
| 2353–r01 | PAWR-Net 2353 首轮补测　逐包比较维度错误 | FAILED |  [原报告](../automation_reports/CV-SincNet/20261213-phase1-pawr-adapter-swap-lora-wisig-s2026122353-r01/report.md) |
| 2353–r02 | PAWR-Net 2353　V21 原失败回放与单支更新对照 | ANALYZED | 第 18 至 20 次与原 V17 记录逐条对齐，两侧旧结果差异为零。 [原报告](../automation_reports/CV-SincNet/20261213-phase1-pawr-adapter-swap-lora-wisig-s2026122353-r02/report.md) |
| 2363–r01 | PAWR-Net 2363　频率跟踪和非相邻窗口的幅相修正 | ANALYZED | V26 在 WiSig 合计多保持 6 条和 5 条，较 V17 多 5 条，等能量撤去任一支各少 3 条。 [原报告](../automation_reports/CV-SincNet/20261213-phase1-pawr-carrier-frames-lora-wisig-s2026122363-r01/report.md) |
| 2373–r01 | PAWR-Net 2373　两支分工的交换与逐包学习 | ANALYZED | V30 相对 WiSig 原 DURA 和定版分别少 2、3 条，相对 LoRa 正式原生实增益和定版分别少 2、5 条。 [原报告](../automation_reports/CV-SincNet/20261214-phase1-pawr-frame-axes-lora-wisig-s2026122373-r01/report.md) |
| 2383–r01 | PAWR-Net 2383　分支方向的全交叉与同剂量撤除 | ANALYZED | LoRa 第 18 至 20 次所有组合均低于正式原生实增益和定版 PAWR-Net。 [原报告](../automation_reports/CV-SincNet/20261214-phase1-pawr-crossed-frames-lora-wisig-s2026122383-r01/report.md) |
| 2393–r01 | PAWR-Net 2393　从零训练同步、逆滤波和去噪 | ANALYZED | 三版都从随机权重开始。 [原报告](../automation_reports/CV-SincNet/20261214-phase1-pawr-direct-inverse-lora-wisig-s2026122393-r01/report.md) |
| 2403–r01 | PAWR-Net 2403　正向信道估计、共轭梯度与学习先验 | ANALYZED | V36 在 WiSig 为 4,464/5,400，较原 DURA 和定版分别 −656、−655。 [原报告](../automation_reports/CV-SincNet/20261214-phase1-pawr-forward-cg-lora-wisig-s2026122403-r01/report.md) |
| 2413–r01 | PAWR-Net 2413　保留整包恢复器的支内滤波与逐包方向组合 | ANALYZED | V40 的 DURA 更新在 LoRa 六次同能量撤除中均显示正贡献，合计 +13 条。 [原报告](../automation_reports/CV-SincNet/20261214-phase1-pawr-branch-subspace-lora-wisig-s2026122413-r01/report.md) |
| 2423–r01 | PAWR-Net 2423　四段联合试探与双支波形修正 | ANALYZED | 预登记的 V44 在 WiSig 相对原生和定版分别为 +5、+3，在 LoRa 分别为 −10、+3。 [原报告](../automation_reports/CV-SincNet/20261214-phase1-pawr-local-tangents-lora-wisig-s2026122423-r01/report.md) |
| 2433–r01 | PAWR-Net 2433　同一观测的时移与相位响应 | ANALYZED | 这轮改变了两条路径生成候选的方式。 [原报告](../automation_reports/CV-SincNet/20261214-phase1-pawr-symmetry-lora-wisig-s2026122433-r01/report.md) |
