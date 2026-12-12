# PAWR-Net 恢复方案评审与测量方程改进

**直接 A 是目前最合适的双侧研发起点。** 它的计算结构在两侧相同，两条路径均有同剂量边际证据。LoRa 的首段配对目标版和 WiSig 的冻结保护排序各自有更强的单侧结果。现有结果尚未证实同一冻结决策在两侧均有稳定净收益。 [直接 A](../automation_reports/CV-SincNet/20261212-phase1-pawr-endpoint-transport-lora-wisig-s2026121793-r01/report.md) · [LoRa 首段](../automation_reports/CV-SincNet/20261212-phase1-pawr-paired-targets-lora-wisig-s2026121853-r01/report.md) · [独立源 V](../automation_reports/CV-SincNet/20261211-phase1-pawr-frozen-adoption-source-v-s2026121521-r01/report.md)

[PAWR-Net 实验与结果索引](PAWR_RECOVERY_EXPERIMENT_INDEX_20261212.md)提供本工作树中每个登记运行的原始结果。更早的 LoRa、WiSig、DURA、实增益和继承式融合可追溯至[恢复研发档案](/E:/codex/home/worktrees/restoration-archive-20261206/CVS-RFFI-repo/research_exports/20261123-20261206-iq-restoration/README.md)。

## 最佳基础与证据口径

| 用途 | WiSig | LoRa | 证据范围 |
|---|---|---|---|
| 正式原生基线 | DURA v1.0。Main 六景均值 79.3730%，低城区 68.8012% | 正式原生实增益。Full 六景均值 82.2967%，低城区 62.1167% | WiSig 每景 168,000 包，LoRa 每景 30,000 包。对应的冻结识别头与物理测试条件不同 |
| 定版 PAWR-Net | 六景 6,756/7,200，较原 DURA +5 | 六景 6,054/7,200，较正式实增益 −8 | 独立源域，两侧配对区间均跨零。启动配置预设主支，仍是必须保留的对照 |
| 同结构研发起点，1793 直接 A | 固定 20% 阈值写回 365 条，两条基线各 +2。固定 50% 阈值移除任一支各少判对 1 条，集中于首组 | 固定 20% 阈值写回 408 条，两条基线各 +9，移除 DURA／实增益分别少判对 3／6 条 | WiSig 新的源 U 留出，LoRa 既有 1613 回放。以冻结默认头的同包 clean 伪类别评分 |
| LoRa 的局部优化，1853 | 最好追平两条基线，clean 有 1 条翻错 | 首段联合在 408 条写回较两条基线各 +10，较直接 A 为 4 改对、3 翻错 | LoRa 两个新增模块各有正边际，回退分别净少判对 2／3 条。未发现新增纠错必须同时依赖两条完整支路的单包 |
| 独立源 V 的冻结保护排序，1521 | 较原 DURA +18、较定版 +19，共 18,000 条受扰判定。配对区间下界为正 | 较正式实增益 −16、较定版 −14，共 5,400 条 | 真实 TX 的独立评分，WiSig 联合仍较仅供体方向少判对 1 条。LoRa 该旧合同的独立源 V 已用完 |

正式原生结果见[正式同包档案](/E:/codex/home/worktrees/restoration-archive-20261206/CVS-RFFI-repo/research_exports/20261123-20261206-iq-restoration/highlights.md)。定版参数与单域训练谱系见[PAWR-Net 定义](PAWR_NET.md)。此处的 WiSig Main 指标使用 Tri-SIG-TIME，与最初 DURA 工程验证的 F50 成绩各自独立。 [DURA 参数、执行和 F50 七景](DURA_V1.md)

## 主要方案与已验证的作用

| 方案 | 关键结果 | 对下一版的含义 |
|---|---|---|
| 纯波形 CNN、U-Net、时频双支、条件扩散、流匹配、物理展开、Transformer | 首轮 7 种独立恢复器都未通过身份与 clean 联合条件。例如低城区源验证，原输入 59.94%，1D U-Net 57.56%，条件扩散 52.56%，条件流 46.67%。随后时频混合 U-Net 改善了粗恢复，R03 接残差在正式低城区由原输入 30.30% 升至 63.95%，仍有 clean 损失 | 波形重建误差是辅助指标。生成式模型适合提供受数据一致性约束的先验候选，其独立源域结果不支持替换强物理基座。 [首轮七路线](/E:/type10-7/automation_reports/CV-SincNet/20261019-phase1-pamf-restoration-selfsup-manysig-m7-r01/report.md) · [R03 正式结果](/E:/type10-7/automation_reports/CV-SincNet/20261019-phase1-restoration-formal-FcrossRX50-s2026092701-r09/report.md) |
| R11、R17、R38/R44、R65、R69 的原生 MAP 与展开 | 固定 F50 的历史低城区从 R11 65.2292%、R17 67.2167% 提升到 R69 68.8899%。R17 不共享版有 4,665,073 参数，R69 为 266,951。R44 的重要性剪枝与低秩版降低参数，却降低识别且 B1 时延增加 | 保留粗恢复、接收算子和数据一致性求解。以真实同包识别与端到端实测时延判断压缩。 [R11](/E:/type10-7/automation_reports/CV-SincNet/20261019-phase1-restoration-formal-nativeMAP-F50-s2026092701-r11/report.md) · [R17、压缩](/E:/type10-7/docs/goals/PAMF_UNSUPERVISED_COMPRESSION_20261020.md) · [R69](DURA_V1.md) |
| LoRa 原生长包实增益与跨域继承融合 | LoRa 原生 Packet U-Net 父版六景 80.9972%、实增益 82.2967%。WiSig 本侧适配实增益单支为 67.7865%，低于 DURA 79.3730%。逐包作用能量融合三次正式验证中，LoRa 差值为 +0.0333、+0.1228、+0.0606 个百分点，WiSig 为 +0.2592、−0.0725、−0.8298 个百分点。WiSig RX 14-7 的低郊区三次均下降逾 7 个百分点 | 跨侧骨架可共用，两侧端点强度差别大。固定把任一路当末端或任意平均，容易让强基线承担整个链条的效果。保留逐 RX 与逐景损伤。 [正式档案](/E:/codex/home/worktrees/restoration-archive-20261206/CVS-RFFI-repo/research_exports/20261123-20261206-iq-restoration/highlights.md) |
| 从零共享物理模型、同一求解器内的增益、模拟器精确对照 | R116 全包谱创新仅得 LoRa 低城区 48.00%、WiSig 60.50%，低于同批源域强基线。R134 定向精度虽有实际求解作用，受扰两景对原生强对照仍大幅落后；R152 精确算子下，标量改为 I/Q 精度仅在 LoRa 低城区、WiSig 低郊区各多正确 1 条。R168 的精确减扰和精确算子则揭示两侧不同的可恢复空间 | 正定或参与 CG 只保证算法形式成立。保留强父模型，并分别归因干扰均值、接收算子、残差精度。模拟器辅助结果只用于定位机制。 [R117 设计](goals/SHARED_DURA_REAL_GAIN_20261206.md) · [R134](../automation_reports/CV-SincNet/20261207-phase1-shared-precision-gain-lora-wisig-s2026120541-r134/report.md) · [R152](../automation_reports/CV-SincNet/20261207-diagnostic-source-v-simulator-precision-lora-wisig-s2026120541-r152/report.md) · [R168 原始诊断](/E:/codex/home/worktrees/r168-wisig-channels/CVS-RFFI-repo/automation_reports/CV-SincNet/20261207-diagnostic-r168-oracle-target-lora-wisig-s2026120761-r02/report.md) |
| 纯幅度与直接边际剂量、定版双支、压缩 | 前序逐档剂量两侧分别 +1、+10/7,200，均跨零；定版双支为 +5、−8。定版完整参数为 WiSig 632,995、LoRa 640,931。减小当时的主恢复器导致大退步，WiSig DURA 学生较定版少 3,589 条；LoRa 宽度减半的实增益少 676 条。动作蒸馏可减少计算，但未解决双支独立贡献 | 保留定版基线与剂量安全约束。待共同结构在两侧获得识别收益后再压缩。 [前序剂量](PACKET_SHARED_RECOVERY_FINAL_20261210.md) · [结构压缩](../automation_reports/CV-SincNet/20261210-phase1-pawr-structured-distill-lora-wisig-s2026121171-r02/report.md) · [动作蒸馏](../automation_reports/CV-SincNet/20261210-phase1-pawr-action-distill-lora-wisig-s2026121193-r01/report.md) |
| 无预设主支、局部对齐、注意力取舍 | 1281 四个源域面板在加入对齐后增加 15、8、31、35 个可纠正判断。WiSig 的短窗整数时延更有效，LoRa 的零时延相位方向更有效。独立优化排序与采纳后，WiSig 可在固定覆盖保留部分纠错，LoRa 仍常漏选或翻错。1601 的对称结构在两侧实际受扰包分别全部选择 DURA、实增益 | 区分候选上限、排序兑现与参考退化。适配层应在可观测的延迟、频率和相位证据之间选择。交换对称和没有数据集标签都不足以证明实际互补。 [候选上限](../automation_reports/CV-SincNet/20261211-phase1-pawr-local-alignment-oracle-lora-wisig-s2026121281-r01/report.md) · [排序／采纳](../automation_reports/CV-SincNet/20261211-phase1-pawr-ranking-adoption-split-lora-wisig-s2026121349-r01/report.md) · [对称创新](../automation_reports/CV-SincNet/20261211-phase1-pawr-symmetric-innovation-lora-wisig-s2026121601-r01/report.md) |
| 同包等剂量、分窗预算、CG 创新注入 | LoRa 1701 在同一个末早幅相方向将剂量 0.6% 降至 0.3%，改对维持 4，翻错从 7 降至 2；残余分窗反而在 0.6% 最好。1579 末步只沿实增益创新方向升／降权，LoRa 有少数独有纠错，但固定 20% 仅选中 51 个机会中的 1 个 | 剂量作用由方向及窗位置决定。学习采纳之前分开看机会落入候选、进入写回、成功排首三层。新测量权重必须越过原有增益投影对照。 [剂量反事实](../automation_reports/CV-SincNet/20261212-phase1-pawr-stage-dose-audit-lora-wisig-s2026121701-r01/report.md) · [实增益投影 CG](../automation_reports/CV-SincNet/20261211-phase1-pawr-donor-cg-lora-wisig-s2026121579-r01/report.md) |
| 更换恢复内核、坐标迁移、局部替换 | 1783 上下文内核在 LoRa 有双路证据；WiSig 残余减小仍可能识别下降。1793 将已经是恢复坐标的分支增量直接送入共享参考后取得双侧正点。1813 的边际排序在共享写回中总体正，但 WiSig 的收益不稳定。1823 首尾替换、1833 幅相、1843 跨窗与 1853 独立目标继续显示整包更新可能放大翻错 | 归因须在接收坐标、恢复坐标和共享参考坐标分别做。把恢复域增量再乘一次信道伴随会改变符号和方向。以直接 A 与 LoRa 首段作为局部真对照。 [内核形状](../automation_reports/CV-SincNet/20261212-phase1-pawr-paired-geometry-lora-wisig-s2026121783-r01/report.md) · [坐标对照](../automation_reports/CV-SincNet/20261212-phase1-pawr-endpoint-transport-lora-wisig-s2026121793-r01/report.md) · [边际](../automation_reports/CV-SincNet/20261212-phase1-pawr-branch-marginal-lora-wisig-s2026121813-r01/report.md) · [1853](../automation_reports/CV-SincNet/20261212-phase1-pawr-paired-targets-lora-wisig-s2026121853-r01/report.md) |

固定一份权重跨两种数据的 2×2 检验也已做过。WiSig 权重在 LoRa 上，两条实际输出事后逐包择优仍比 LoRa 正式实增益少判对 802/7,200 条。LoRa 权重在 WiSig 上，两条输出择优比原 DURA 少 1,921/7,200 条。现有单权重方案的跨域损失已出现在恢复输出，选路头的改动难以补足。当前双侧单域训练的实验验证的是共同算法和分支结构。 [2×2 独立源域检验](../automation_reports/CV-SincNet/20261211-phase1-pawr-packet-branch-selector-lora-wisig-s2026121217-r02/report.md)

首轮七种网络按表中顺序得到的低城区 AsF 源域准确率为 52.50%、57.56%、54.61%、52.56%、46.67%、52.61%、51.06%。六景平均原始 IQ 的 NMSE 从 2.01352 降到各版的 0.08450 至 0.26448，低城区识别仍全部较冻结 AsF 原输入 59.94% 下降。这个同一对照直接证明，RMSE 或 NMSE 无法单独为恢复方案定版。 [七种网络逐行结果](/E:/type10-7/automation_reports/CV-SincNet/20261019-phase1-pamf-restoration-selfsup-manysig-m7-r01/report.md)

先前 1763 把尺度和形变分离后，LoRa 可纠正范围从 10 条增至 21 条，但新增方向同时带来更多翻错，观测残差选择没有采用这些方向。1853 首段在 1,800 次受扰判定上相对直接 A 的增量为 1 条，约 0.056 个百分点。现有改法只挖出局部机会，大幅改善仍需扩大有效方向，并压低几乎同量出现的翻错。 [1763 分量转移](../automation_reports/CV-SincNet/20261212-phase1-pawr-component-transfer-lora-wisig-s2026121763-r01/report.md) · [1853 回退](../automation_reports/CV-SincNet/20261212-phase1-pawr-paired-targets-lora-wisig-s2026121853-r01/report.md)

1281 的新面板给出这一空间的尺度。每侧 1,800 个受扰观测中，包含对齐、端点与整包混合的全集合，可事后找到 WiSig 65 条、LoRa 165 条两种主对照都错而集合内有正确候选的观测。该计数使用真值挑选，未扣除实际应用中可能引入的翻错。大幅改善的方向是让这些跨尺度的有效方向由可观测的物理证据产生和兑现，避免研究仅围绕已经局限于 0.6% 小修正的狭窄菜单。 [候选覆盖与原始对照](../automation_reports/CV-SincNet/20261211-phase1-pawr-local-alignment-oracle-lora-wisig-s2026121281-r01/report.md)

R117 分窗版在困难两景中，相对同权重关停增益，LoRa 净增 18 条，WiSig 净少 5 条。相对同剂量增益，WiSig 仍净增 6 条，说明频谱分配与启用整个增益机制的效应有差异。从零训练的 2,318,577 参数扩宽锚点版，在独立源 V 相对强基线，LoRa 六景低 6.36、WiSig 低 8.81 个百分点。后续扩容量优先用于可辨识的残差与先验，避免用更宽的整包输出头重新学习已经稳定的强基座。 [R117 同权重消融](../automation_reports/CV-SincNet/20261206-phase1-shared-proximal-gain-lora-wisig-s2026120541-r117/report.md) · [扩宽锚点源 V](/E:/type10-7/automation_reports/CV-SincNet/20261208-phase1-independent-relative-map-wide-anchor-lora-wisig-s2026120801-r01/report.md)

LoRa 的早期动作学生有 10,303/10,800 条选择 1.2% 最高剂量。把同一写回集合限制到 0.3% 后，比仍可写满五档的版多判对 5 条，并回到正式原生实增益的总判对数。后续 1701 又观察到不同方向的最佳剂量不同。实际训练需拟合相邻剂量的条件收益和翻错，而非从一次最高剂量的通过状态推断其他剂量。 [动作剂量饱和修复](../automation_reports/CV-SincNet/20261210-phase1-pawr-ordinal-dose-lora-wisig-s2026121207-r03/report.md)

## 观测模型与底层改动

本任务的 (x) 是清洁的地面接收参考，包含需要保留的发射机细节。额外星地观测写为

\[
y=A_\theta x+b+\epsilon,\qquad
A_\theta x=m\odot(H_hT_\tau x)+q\odot\overline{H_hT_\tau x}.
\]

\(H_h\) 近似包内准静态多径，\(T_\tau\) 表示残余同步轨迹，\(m,q\) 包含主复响应与镜像。\(b\) 是可结构化预测的叠加扰动，\(\epsilon\) 为其余随机残差。现有 DURA 将部分同步效应吸收进 FIR、主系数与镜像系数。这里保留 \(T_\tau\) 的显式位置用于分组和对照。在单包且未知 \(x\) 的条件下，这几项存在尺度、相位和时延的耦合，需要配对训练、带内归一与相邻窗口旁证才能约束。 [DURA 接收作用](DURA_V1.md)

精确模拟器诊断的六景中，LoRa 从 74.27% 到仅精确减扰的 91.08%，再到完整反演 93.47%。WiSig 对应为 70.45%、72.94%、79.99%。因此 LoRa 的更大改进空间首先是残差的定向估计，WiSig 更依赖之后的接收算子和反演。精确元数据只在既有模拟器辅助诊断可得。 [R168 原始诊断](/E:/codex/home/worktrees/r168-wisig-channels/CVS-RFFI-repo/automation_reports/CV-SincNet/20261207-diagnostic-r168-oracle-target-lora-wisig-s2026120761-r02/report.md)

### 晚步测量精度，r1863 实现

由直接 A 保留原生粗恢复和第一阶段，将新 DURA 回波先验限制在晚步。当前窗用于决定局部方向，交错窗的同号支持用于限制该方向超出旧先验的幅度。实增益的 1853 幅度修正继续保留为输出域候选。另在同侧配对样本上用 \(y-A_\theta x_{\mathrm{aligned}}\) 的频谱残差功率训练精度头。这个残差也含算子误差，需要把学到的量解释为有效测量精度。

第二阶段的 CG 代价为

\[
J(x)=\tfrac12\|W^{1/2}(y-A_\theta x)\|_2^2+\tfrac{1}{2s^2}\|x-p\|_2^2,\qquad
W=\sigma^{-2}D^{1/2}F^*\operatorname{diag}(e^\ell)FD^{1/2}.
\]

\(p\) 是晚步先验，\(D\) 是原实数对角测量精度，\(F\) 为相应窗口 FFT，指数谱权保持严格正值。\(A_\theta\) 有镜像项时为实线性，使用对应实内积和伴随 \(A_\theta^*\)。同一个 \(W\) 进入残差与法方程，局部修正通过 \(A_\theta^*W A_\theta+s^{-2}I\) 执行两次 CG 更新。谱权等于一时退化为原晚步更新。这里的 \(W\) 改变数据项的度量，求解器内部数值预条件属于另外一种改动。 [CG 正定条件](https://see.stanford.edu/materials/lsocoee364b/11-conj_grad_slides.pdf#page=4) · [学习先验与数据一致性](https://pmc.ncbi.nlm.nih.gov/articles/PMC6760673/)

精度头把谱对数权 \(\ell\) 在窗内居中，并用归一化残差谱功率 \(E_k\) 优化 \(\tfrac12 \sum_k(E_ke^{\ell_k}-\ell_k)\)，另惩罚 clean 及受扰状态的非必要调权。正定只约束求解器的数值性质。估计的 \(A_\theta\) 有偏时，高权重可能放大偏差，两次迭代的实际更新也受初始点和条件数影响。配对验收因此比较启用精度前后的真实判定，以及在相同写回条件下只替换或移除一支的结果。

WiSig 的精度在同包 8 个 32 点子窗估计。LoRa 保留长包帧内谱证据，映射到每帧的 256 点求解窗。长度用于选择重叠与频率索引，模型不读取数据集名称作分支决策。两侧分别训练自己的权重，尚无一份权重同时使用两个域仍有效的证据。

更长的输入适配可在有效 IQ 上同时计算 32、128、256 点候选时间尺度，并沿重复结构扩展到帧间。短窗拟合延迟或局部相位，另一个不重叠窗口验证同一参数是否仍能解释接收残差。较远窗口的证据需要同时满足归一互相关、时延或相位不确定度和留窗验证；能量相近本身没有通过条件。WiSig 旧实验观测到较大的分支输出相对时延，LoRa 旧实验在已有同步坐标中相对时延较小，因而两类候选都需提供给本包证据评估。区分秒、采样点和帧索引，可以避免将包长当成干扰类型。 [相对对齐的同包实测](../automation_reports/CV-SincNet/20261211-phase1-pawr-local-alignment-oracle-lora-wisig-s2026121281-r01/report.md)

对照含晚步单改、幅度单加、精度单加、联合、首段联合和限角联合。每款在同窗同剂量下比较停用整个 DURA、停用整个实增益、回退 DURA 新先验、回退新增益及其精度。停用实增益时同时将 \(W\) 恢复到原精度。固定 1793 方向和 1853 首段波形均参加对照。clean 保护用原 IQ 与两端点的能量、复相关、谱形差异，基于已知源域视图是否受扰训练。它在没有候选写回时参与原始 IQ 回退。

```mermaid
flowchart LR
    Y[当前受扰 IQ] --> D[原 DURA 粗恢复和第一阶段]
    Y --> G[实增益特征和频谱残差]
    D --> P[跨窗支持约束晚步先验]
    G --> W[正的频谱精度]
    P --> C[晚步加权 CG]
    W --> C
    G --> M[局部幅度修正]
    C --> K[同窗同剂量联合候选]
    M --> K
    Y --> Q[独立 clean 证据]
    K --> O[恢复 IQ 或原参考]
    Q --> O
```

这里的完整联合与单支差值需使用同一个实际写回集合。若用 \(C_D,C_G,C_{DG}\) 表示三种波形的正确总数，则两支的贡献证据分别为 \(C_{DG}-C_G\) 和 \(C_{DG}-C_D\)。另用 \(C_0\) 表示同一参考上撤下两支更新的结果，可以计算交互效应 \(C_{DG}-C_D-C_G+C_0\)。两支各有正的总体贡献，与逐包只在两支都存在时才纠错，是两项不同的可测结果。1853 的 LoRa 首段满足前者。

**r1863 实测。** WiSig 在固定 20% 的 349 条写回中，晚步联合相对直接 A 为 2 改对、1 翻错，相对原 DURA −1、定版 +1。LoRa 在匹配 5% 的 88 条写回中，晚步联合相对直接 A 为 4 改对、2 翻错，两条基线各 +4，撤下 DURA／实增益分别少判对 2／4 条，另有 1 条 clean 翻错。更宽覆盖中，单独接入测量精度可产生 3 条两支共同才能纠错的观测，但总体仍多翻错。LoRa 1853 首段在 408 条写回中的 +10/+10 仍然领先。 [两侧实测及消融](../automation_reports/CV-SincNet/20261212-phase1-pawr-weighted-measurement-lora-wisig-s2026121863-r01/report.md)

### 先估计干扰，再计算残差精度，r1873 实测

实增益新增复干扰预测和剩余误差精度两个输出，DURA 经晚步反演学习逐窗信任系数。实增益用同包、同信道、独立噪声的受控配对训练。DURA 用本域物理包的 clean 与受扰配对训练，两个模块分别只使用同一侧数据。下表来自[1873 两侧结果和分组消融](../automation_reports/CV-SincNet/20261212-phase1-pawr-conditional-measurement-lora-wisig-s2026121873-r01/report.md)。WiSig 为新留出，LoRa 为 1613 已有回放。

| 固定 50% 阈值，每侧 1,800 条受扰判定 | WiSig | LoRa |
|---|---:|---:|
| 原生基线／定版 PAWR-Net 保持同包 clean 类别 | 1,688／1,687 | 1,472／1,472 |
| 实际写回 | 882 | 895 |
| 0.6% 自适应联合相对原生／定版 | +3／+4 | +6／+6 |
| 撤下 DURA／实增益方向的净损失 | 4／4 | 4／7 |
| 新求解增量取原始幅度，相对原生／定版 | +6／+7 | +2／+2 |
| 新求解原始幅度相对原生的两组净差 | +3、+3 | −3、+5 |

对叠加干扰做逐包等权的相对误差分解后，两侧暴露出不同问题。WiSig 原始估计与真实加噪方向的平均余弦仅 0.182。即使为整批观测事后拟合最优的减扰常数，平均相对噪声误差仅下降 0.44%。LoRa 平均余弦为 0.903，扣除原始估计后误差下降 78.52%，但反演后写回仍有大量翻错。前者优先查低信噪比方向估计和信道反演，后者优先查恢复参考已消除的分量及剩余剂量。这个分析用于明确物理问题，两侧仍验证同一套候选，模型根据本包证据作决定。

### 面向更大增益的三条底层改法

1. **先估计残差的条件均值，再学习精度。** 对每个源 clean 包生成互相独立、物理参数受控的多种受扰观测。训练外来干扰均值 \(\hat b\) 与预测误差精度 \(\hat W\) 两个输出。在实际求解里将 \(y\) 换成 \(y-\hat b\)，同时用同一 \(\hat W\) 加权残差和法方程。比较只减扰、只调精度、两者联合及同样剂量的外加幅度修正。在单观测下用留窗一致性和幅度界约束 \(\hat b\)。LoRa 的精确减扰诊断表明这一方向有较大潜在空间。
2. **将 DURA 的几何更新和实增益的幅度更新分配给可观察的子空间。** DURA 先对稳定的主／镜像响应与有限时延基更新，实增益只补偿共识频带上的有界幅度响应。先评估在早步、晚步、短窗与长窗的单支边际，再根据匹配测量残差选可用窗口。若早晚两步在完整包放大同向误差，保留局部支持区而减少全包写回。对新候选测出多少基线错包确实可纠正，再决定选择头训练预算。
3. **将参考保护、机会检出、候选排序和实际剂量做成可独立审计的决策。** 无写回时先看独立的 clean 证据；参考不可靠且存在双支一致的修正时才进入候选比较。对候选族按实测剂量边际分别预测改对、翻错，弱置信时保留已有参考。训练只用本侧允许的冻结教师伪标签，两个恢复分支的波形拟合保持配对 IQ。比较时同时记录未覆盖机会、已覆盖漏选、阈值否决和翻错。LoRa 的历史数据表明，仅提高翻错代价会同时减少纠错。

联合求解从 DURA 的先验 \(p_k\) 出发，由实增益提供测量坐标下有符号的 \(\hat b_k\) 和剩余误差的 \(W_k\)。底层更新可写作

\[
(A_\theta^*W_kA_\theta+s^{-2}I)\Delta_k
=A_\theta^*W_k(y-\hat b_k-A_\theta p_k),\qquad x_{k+1}=p_k+\Delta_k.
\]

在源域训练中，对同一包固定接收作用、改变叠加干扰，监督可预测的残差均值。估计精度时以去均值后的残差为监督对象。均值和精度各有单独的零化反事实。推理只读取当前 IQ。1863 验证了测量精度，1873 增加了均值和可学习的减扰系数。两侧固定 50% 阈值下，自适应仅减扰与自适应联合的逐条判定正确性完全相同，尚未得到继续增加精度网络复杂度的依据。

对于用户要求的显著提升，后续比较需同时达到两个层面。第一层是扩大两侧可纠正的范围，并在留出包上保住与各自两条主基线的差距及 clean。第二层是固定同一决策结构，在两侧同窗、同剂量下移除任一分支都损失实际收益，两侧还有新的独立样本可判定。LoRa 180 包独立源 U 只用于冻结后复验，仍属于伪类别机制证据。满足两侧已有晋级条件后才访问正式七景。对已曝光目标场景的历史观察只保留已有解释，不回流选模。

| 环节 | 实际判据 | 能推翻该机制的现象 |
|---|---|---|
| 参考回退 | 无写回处的 clean 改对、翻错，以及额外回退的受扰包 | 更宽松的阈值增加通过量，参考漏判仍在，或原有受扰收益被回退抵消 |
| 波形候选 | 旧合集之外，哪些已确认错判的包能被新方向改对 | 换新网络后写回方向确有变化，候选覆盖上限仍不增 |
| 分支合作 | 同包同剂量单支移除和新增模块逐一回退，分别报告两组 | 联合净收益来自单支回退仍能达到的正确集，同一方向在另一独立组翻错占优 |
| 排序与采纳 | 固定切换数下的改对、翻错和漏选。实际阈值下再记录写回总量 | 采纳在相同覆盖只压低翻错但同时失去纠错，或自由覆盖几乎无写回 |
| 正式性能 | 逐景、逐 RX/TX、clean、与原生和定版 PAWR 的同包净差 | 均值有改善却在某个真实接收组出现显著退步，或独立复验未复制收益 |
