# 开放注册中的身份验证和动态边界

本阶段定位 **26 类下“已知但提名错误”与“未注册”的混淆**，并检验在同条查询上限制注册后新增误收的办法。当前 [独立拒识器](OSR_STANDALONE_20261226.md) 在没有身份提名时完成判定。域适应与注册现用 SCALR R88。[R88 配对联测](../automation_reports/CV-SincNet/20261227-phase2-osr-clean-r88-wisig-s2026092701-r01/compare.html)单列。此前的 R17B、R42 与 R20 均保留原始版本。结论来自已曝光的单接收机开发面板。P0 仍未通过。

[R88 开集跨轮对照](OSR_R88_DEVELOPMENT.html)固定同批提名，对比 R67、R70 至 R86。完整指标按日期和六种场景分别列出。

[历史交互总表](OSR_DEVELOPMENT_20261226.html) 按原始受扰、双路 DURA、日期、信道和注册阶段查看。各行的 B、C、A、R、H、AUROC 和 OSCR 使用同一模型和同一工作点。表中正确接收是全体已知里既接受又认对的比例。

## R88 固定提名后的联测复盘

WiSig RX1-20，5-shot，单种子，03/08 注册，03/15 和 03/23 查询。使用 R88 neighbor 的 S0Q0 提名，拒识器独立处理同一份 practical 的接收与 DURA 双路。末轮 R88 关闭拒识识对 806/1248。正确损失至多 2 个百分点意味着至少保留 782 条正确身份。未知拒识至少 90% 意味着 480 条未知最多误收 48 条。

|独立拒识器|6 台 H|11 台 H|16 台 H|26 台 H|末轮正确接收|末轮未知拒识|末轮正确损失|
|---|---:|---:|---:|---:|---:|---:|---:|
|R67 对照|59.16%|54.97%|57.74%|58.33%|53.04%|64.79%|11.54 pp|
|R74 分段修正|59.16%|58.01%|60.20%|58.47%|49.68%|71.04%|14.90 pp|
|R75 分组似然|59.16%|58.96%|60.49%|55.86%|49.84%|63.54%|14.74 pp|
|R76 双核同峰|62.85%|59.84%|61.72%|58.32%|50.64%|68.75%|13.94 pp|
|R77 逐台密度|65.13%|60.23%|59.66%|55.93%|43.75%|77.50%|20.83 pp|
|R78 跨字段投影|57.89%|54.22%|57.46%|56.21%|53.21%|59.58%|11.38 pp|
|R79 峰值分歧|62.63%|59.64%|60.46%|57.44%|44.87%|79.79%|19.71 pp|
|R80 时间位置关系|54.44%|52.16%|53.45%|52.49%|57.13%|48.54%|7.45 pp|
|R81 同机角度|60.73%|56.94%|58.25%|58.21%|52.16%|65.83%|12.42 pp|
|R82 双侧校正|64.34%|59.36%|60.94%|56.29%|49.76%|64.79%|14.82 pp|
|R83 整库角度响应|63.41%|58.51%|59.52%|56.23%|50.96%|62.71%|13.62 pp|
|R84 同模板加权|64.06%|61.26%|61.60%|57.81%|46.63%|76.04%|17.95 pp|

H 为正确接收与未知拒识的调和平均。各行整套规则从头用到尾。表中只比较已冻结版本，不依据分阶段最高值拼接策略。

- **上游与拒识分开检查。** [固定 R67 的配对](../automation_reports/CV-SincNet/20261227-phase2-osr-clean-r88-wisig-s2026092701-r01/report.md)中，R17B 换到 R88 后末轮正确接收从 38.78% 升至 53.04%，同一批 practical 的成员判定完全保留。固定 R88 全部换成 clean，正确接收升至 63.94%，未知拒识升至 78.96%，仍有 265 条正确提名被拒。
- **先检查相同误收预算。** [R76](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r76/report.md) 前三轮 H 较对照提升 3.69、4.87、3.97 个百分点。26 台时，在误收 48 条的排序诊断中，R76 保留 442 条正确身份，R67 保留 417 条。R79 固定点的拒识更高，但同预算只保留 411 至 414 条。排序诊断不改决策阈值。
- **同一错误会跨天重复。** [R80 的跨日分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r80/results/cross_day.csv)显示，末轮两路首选在跨日同一未知设备上重合 21.42%，不同未知设备仅 3.59%。后续检验首选模板的绝对匹配强度和与本机支持的偏离，单独跟踪全程未知反复误收与新增设备误拒。
- **节省研发时间。** 相同特征空间的规则消融共享判定前的单包响应，R79 末轮复算 1728 条决策耗时 0.083 秒，特征提取另计。改变输入空间时按 R80 重建支持与查询特征，R88 已有冻结提名仍可逐 ID 配对。跨日和跨方法分析始终在评分侧完成。

### 从模板偏好到身份混淆

[同机角度](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r81/report.md)在末轮把 363/480 条未知的首选集中到一台设备。用其他注册设备可以估计这个偏差。[双侧校正](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r82/report.md)将角度首选正确率从 30.05% 提至 51.68%，原有 363 条中有 343 条移向其他模板。纠正首选偏好仍需同时核对实际误收数和正确损失。

[整库响应](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r83/report.md)与[同模板加权](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r84/report.md)在相同 R88 提名下比较了 15267 对记录。11-20→8-3 的部分原始证据有正向分离，最终加权分数仅使真正的已知在 27.9% 的比较中胜出。7-14→20-12 在包括原始响应和最终分数的 14 项比较中都低于 50%。前者值得单独隔离聚合损失，后者需要能区分不同发射机的新证据。具体设备名只用于诊断。

末轮四个新主版在误收 48 条的排序比较中分别保留 386 至 394、415 至 417、386、425 至 426 条正确提名。参照 R76 为 442 条，目标至少 782 条。128 列现有分数即便按 R88 提名独立设单调判定，在满足已知两项要求时仍至少误收 90 条。本结论限于已曝光的同一面板。后续不将分阶段最佳拼成部署方法。

## 截至 r69 的经验教训与研发取舍

**优先寻找能改变已知与未知相对排序的证据。** 在 WiSig RX1-20 的 26 类恢复路上，原次选对齐 r65 接收 74.36% 的已知、拒绝 64.58% 的未知，正确接收为 46.79%，正确损失为 8.57 个百分点。该版本仍作配对研究对照。当前没有满足三个 P0 条件的发布版本。

|研究问题|同包证据|由此采取的做法|
|---|---|---|
|外部身份识别错了，是否只改拒识就能修复|[r56 身份分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r56/results/bottlenecks.csv)中，R17B 的 557 条已知错误有 475 条即使给出正确新旧分组也排错。固定身份提名，正确接收上限为 691/1248|同时报告关闭拒识正确率、接收率和正确接收率。独立拒识保持可替换，新增设备组内排序问题交给身份识别侧处理|
|哪些补充证据值得保留|[r63 方向与强度](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r63/results/effects.csv)中，降低新增证据强度的平均 AUROC 收益为 3.37 个百分点。同一低强度下单换方向只改善约 0.1 个百分点。[r64 跨日分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/results/transfer.csv)显示，登记日 20/26 台贡献为正的联合方向，对跨日已接收错认与误收未知的增量 AUROC 只有 43.58%|保留功放单分支与强度匹配对照。登记日分离只作机制检查，另外核对两个日期和逐台删除后的变化|
|降低固定未知净误收，是否表示边界稳定|[r65 注册结果](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r65/report.md)中，最后一次增量前后均为 170 条误收，但其中 15 条新放行、15 条被拦截。H 较 r62 首选仅高 0.022 个百分点，设备配对重采样中仅 51.29% 的次数更高|跟踪新增误收与消除误收，以及同一台设备在注册前拒绝、注册后接对的联合事件。微小均值收益须结合设备组成判断|
|估准偏移后，继续校准能否解决主要问题|[r66 参考分布](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r66/results/preference_shift.csv)在末轮与未知响应的中心化方向余弦达 0.977，校正仍多放行了未知。[r67 排序边界](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r67/results/rank_obligations.csv)显示，登记位移相较功放单独归一少误收 18 条、少接对 13 条，顺序零变化。固定未知拒识至少 90% 时最多接收 46.79% 的已知|保留校准作为工作点控制。新方法同时检查排序翻转、达到双 90% 所需改变的配对数和正确接收损失|
|支持样本中有一条影响很大，能否直接判为未知|[r68 逐条删样](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/results/influence.csv)中，159/170 条误收在五种删样下始终被接受。统一扣分净少误收 3 条、少接对 21 条。[同模板内](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/results/influence_template.csv)主版增量对认对组与错认组的排序胜率分别为 30.30% 和 51.19%|保留单条影响作为诊断。先分离设备之间的固有差异与设备内部异常，再考虑把它作为拒识分数|
|隐藏已有模板能否模拟从未注册设备|[r69 同一候选集合比较](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r69/results/pair_by_omission.csv)时，末轮模拟未知与真实未知的平均 AUROC 相差 15.15 个百分点。原本误收的固定未知有 95/170 在移除前两名后仍通过全局门限，错认已知也有 301/344 通过|区分只隐藏末端身份和在登记统计中排除设备两种操作。保留轻量配对计算作诊断，不直接用共同响应强度判为未知|

### 下一轮怎么验证

1. 以每台当期五条支持为限，考察某个候选在整个登记库中是否对多种异机响应都偏高，同时检查一条查询是否能从多台相邻设备持续得到支持。所有统计在访问查询前从已登记支持冻结。
2. 把错误分成原本认对却被拒、已知错认仍接受、未知误收三组。先检查校正是否对前两组产生相反影响，再报告固定工作点、逐日、同首选模板、相近分差和按台重采样结果。查询标签只用于独立评分和事后归因。
3. 复用版本一致的盲特征和历史判定对照。单包代价另外实测。r68 逐条删样的本机纯匹配中位数约为 r65 的 4.7 倍，还需额外约 45.63 MiB 的派生数组。后续优先用可在注册时预计算、可单包更新的统计。
4. 上述结论只覆盖已有曝光的单接收机单种子开发面板。对新设备、其他接收机和不同注册次序的泛化，仍需按协议通过开发要求后独立验证。

## 为什么正确识别和成员判定需要分开

设 B 是关闭拒识的已知正确率，u 和 v 分别为正确提名和错误提名条件下的接收率，F 为未知误收率。所有条件概率均从同一按类等权的经验分布导出。则

\[
A=Bu,\qquad C=Bu+(1-B)v,\qquad R=1-F .
\]

P0 要求 C≥0.90、R≥0.90、B−A≤0.02。因此 0<B<1 时同时需要

\[
u\ge 1-0.02/B,\quad
v\ge (0.90-B)/(1-B),\quad
F\le 0.10 .
\]

这些是必要条件。已知错误身份照常计错，v 的下界刻画了三个验收指标共同要求的成员分辨能力，并非鼓励错误放行。当前 R17B 以及历史 R42 的 26 类结果如下。

|输入|B|正确提名至少接收|错误提名中的已知至少接收|未知最多接收|后两者接收差至少|
|---|---:|---:|---:|---:|---:|
|R17B 原始|45.59%|95.61%|81.62%|10%|71.62 个百分点|
|R17B 恢复|55.37%|96.39%|77.59%|10%|67.59 个百分点|
|历史 R42 原始|44.23%|95.48%|82.07%|10%|72.07 个百分点|
|历史 R42 恢复|56.73%|96.47%|76.89%|10%|66.89 个百分点|

以 r06 双路为例，正确提名接收 94.49%，错认已知接收 78.70%，未知接收 71.46%，后两者仅相隔 7.25 个百分点。单纯提高分类置信度门限会一并拒绝弱已知。按同一宏权重，任取一条已知和一条未知，两者分别通过与未通过时，已知分数必然更高。因此 AUROC≥C×R。双 90% 所需的 AUROC 至少为 81%，且还要保护实际正确率。

## 已有的动态更新证据

[r06 表征与条件扩张](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r06/report.md) 从旧边界和新边界的交集出发，仅当本批支持更有说服力时放行原来被拒的记录。对当前记录重算既往函数，注册时只保留合法支持和模型。10 台全程未知共 480 条记录，六次注册的最大误收增长为 5 条，即 1.04 个百分点。双路末阶段相对无此约束的版本，少误收 66 条未知、少放行 64 条错误提名，同时误拒 29 条本来可以认对的已知。绝对未知拒识仍只有 28.54%。

[r07 与 R20 联测](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r07/report.md) 严格复用 r06 同条门控，只替换提名时，原始输入 26 类下正确接收总数从 514 增至 528，双路从 669 降至 660。局部再放行在原始受扰增加 8 条正确和 3 条未知误收，双路末阶段没有新增接收。不同闭集开发划分的相对名次不自动迁移。

## 六十八轮结论及可复用结果

表内统一为双路 DURA、26 类、相同 5-shot 注册序列，各行均为发布前指定的主方法。各率为百分数，损失和三次注册中的最大误收变化为百分点。r21 起使用 R17B。r07 为历史 R20，r02 至 r20 的其余记录为历史 R42。每阶段的同权约束按各自关闭拒识的提名核对。

|实验|已知接收|正确接收|接收错认|正确损失|未知拒识|AUROC|最大误收变化|联合成功|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|[r02 核解释量](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r02/report.md)|83.97|51.20|32.77|5.53|26.67|63.08|+3.96|8.96|
|[r03 整类留出](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r03/report.md)|85.18|53.37|31.81|3.37|30.21|64.63|+23.54|29.17|
|[r04 局部扩张](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r04/report.md)|86.06|52.56|33.49|4.17|28.13|64.30|+15.42|15.21|
|[r05 跨日配对](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r05/report.md)|89.90|52.16|37.74|4.57|29.38|62.83|+7.71|5.63|
|[r06 表征学习](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r06/report.md)|87.66|53.61|34.05|3.13|28.54|66.57|−0.83|8.33|
|[r07 R20 联测](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r07/report.md)|87.66|52.88|34.78|3.13|28.54|66.60|−0.83|8.13|
|[r08 源端未知暴露](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r08/report.md)|93.19|54.25|38.94|2.48|18.96|63.14|+15.63|6.88|
|[r09 匿名方差方向](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r09/report.md)|91.51|53.61|37.90|3.12|14.79|56.60|+3.75|2.92|
|[r10 等规模留设备](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r10/report.md)|87.50|51.44|36.06|5.29|39.38|65.45|+5.62|15.00|
|[r11 前导码跨段验证](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r11/report.md)|91.03|52.80|38.22|3.93|30.42|64.24|+10.83|5.21|
|[r12 频偏漂移与碰撞](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r12/report.md)|89.34|52.64|36.70|4.09|27.92|62.95|+5.21|3.54|
|[r13 局部极值与秩](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r13/report.md)|96.63|56.25|40.38|0.48|12.29|64.49|+18.12|13.54|
|[r14 去频偏与响应](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r14/report.md)|84.38|50.00|34.38|6.73|35.83|66.34|+17.50|8.12|
|[r15 频偏困难负例](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r15/report.md)|91.35|53.29|38.06|3.45|33.54|65.41|+13.54|8.96|
|[r16 同包双路融合](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r16/report.md)|86.70|52.08|34.62|4.65|40.83|68.49|+12.08|15.42|
|[r17 双路质量加权](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r17/report.md)|93.03|54.65|38.38|2.08|33.12|66.80|+17.50|6.04|
|[r18 共同误收负例](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r18/report.md)|94.55|55.45|39.10|1.28|21.67|67.10|+15.42|6.46|
|[r19 准入事件重放](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r19/report.md)|81.57|48.24|33.33|8.49|48.12|70.59|+3.54|10.83|
|[r20 双向邻域校正](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r20/report.md)|77.32|48.56|28.77|8.17|37.50|61.00|+8.75|13.33|
|[r21 独立拒识与 R17B](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r21/report.md)|81.57|47.52|34.05|7.85|48.12|70.59|+3.54|10.00|
|[r22 短训练字段带边四频点](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r22/report.md)|75.56|44.63|30.93|10.74|55.62|71.05|+2.08|10.63|
|[r23 首次准入与正例保护](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r23/report.md)|83.17|49.60|33.57|5.77|48.33|72.72|+3.13|9.58|
|[r24 旧身份复核与撤销](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r24/report.md)|78.45|47.04|31.41|8.33|54.37|75.03|+2.50|11.67|
|[r25 新设备身份交接](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r25/report.md)|74.76|46.23|28.53|9.13|55.42|72.25|+2.29|12.29|
|[r26 短训练字段分段残差](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r26/report.md)|78.69|47.84|30.85|7.53|53.54|72.85|+3.12|13.13|
|[r27 交错周期自监督](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r27/report.md)|82.21|49.36|32.85|6.01|51.67|73.54|+3.33|12.50|
|[r28 跨日身份对比](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r28/report.md)|62.98|40.38|22.60|14.98|58.75|65.14|+3.75|3.96|
|[r29 注册分数校准](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r29/report.md)|75.88|46.07|29.81|9.29|57.92|72.26|+2.71|11.46|
|[r30 双训练字段响应](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r30/report.md)|78.53|47.28|31.25|8.09|53.96|72.15|+4.17|10.42|
|[r31 虚拟注册顺序轮换](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r31/report.md)|87.58|51.36|36.22|4.01|40.00|68.40|+14.17|12.92|
|[r32 移除赢家的配对差](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r32/report.md)|82.45|48.96|33.49|6.41|48.75|72.41|+7.50|12.08|
|[r33 模板端点复核](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r33/report.md)|63.62|42.87|20.75|12.50|59.38|66.53|+8.12|17.92|
|[r34 源端跨日精度矩阵](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r34/report.md)|82.13|49.20|32.93|6.17|52.08|73.36|+3.75|13.54|
|[r35 参考设备响应](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r35/report.md)|78.37|46.15|32.21|9.21|57.29|75.71|+3.54|12.08|
|[r36 响应水平与形状](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r36/report.md)|77.48|46.31|31.17|9.05|59.17|74.58|+2.29|13.12|
|[r37 成对排序](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r37/report.md)|78.85|46.47|32.37|8.89|56.88|75.45|+5.21|11.67|
|[r38 双边滤波](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r38/report.md)|77.08|45.91|31.17|9.46|58.13|75.36|+4.38|12.92|
|[r39 支持集系数迁移](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r39/report.md)|75.00|44.95|30.05|10.42|58.13|75.08|+3.33|13.96|
|[r40 成组竞争](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r40/report.md)|77.72|46.23|31.49|9.13|55.42|74.30|+3.12|13.96|
|[r41 条件残差](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r41/report.md)|70.43|43.19|27.24|12.18|42.29|62.05|+4.38|15.42|
|[r42 全响应匹配](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r42/report.md)|64.90|39.50|25.40|15.87|60.62|69.24|+2.92|13.54|
|[r43 跨周期相位斜率](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r43/report.md)|74.68|44.47|30.21|10.90|58.75|75.23|+4.17|13.33|
|[r44 重复测量修正](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r44/report.md)|78.53|46.23|32.29|9.13|58.12|75.60|+1.67|11.46|
|[r45 镜像三阶差分](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r45/report.md)|78.69|46.23|32.45|9.13|56.88|75.51|+3.54|11.25|
|[r46 周期相干度](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r46/report.md)|80.13|46.79|33.33|8.57|55.00|75.51|+2.92|11.04|
|[r47 参考特征可靠度](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r47/report.md)|81.97|48.80|33.17|6.57|55.21|76.83|−0.42|11.25|
|[r48 地面均值与星上中心库](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r48/report.md)|41.99|27.16|14.82|28.21|66.04|58.04|+2.92|14.17|
|[r49 注册类内协方差](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r49/report.md)|79.89|47.20|32.69|8.17|59.17|73.20|+1.67|17.71|
|[r50 跨版本新增准入](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r50/report.md)|69.87|43.99|25.88|11.38|66.88|74.81|−1.46|18.13|
|[r51 跨日方向软校正](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r51/report.md)|80.69|48.32|32.37|7.05|57.92|77.09|−0.83|12.29|
|[r52 登记中心差保护](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r52/report.md)|83.49|49.68|33.81|5.69|53.75|77.14|−0.42|9.38|
|[r53 频率与神经证据确认](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r53/report.md)|82.85|48.40|34.46|6.97|53.54|77.94|−1.25|8.75|
|[r54 八相位响应耦合](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r54/report.md)|86.22|51.12|35.10|4.25|46.88|75.01|+0.42|8.13|
|[r55 模板竞争份额](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r55/report.md)|77.96|47.28|30.69|8.09|59.17|77.30|−1.25|13.75|
|[r56 局部易混区域](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r56/report.md)|71.23|43.99|27.24|11.38|65.21|75.80|+1.46|16.67|
|[r57 旧模板恢复和复核](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r57/report.md)|74.20|46.31|27.88|9.05|61.67|75.79|+0.21|13.75|
|[r58 按恢复条件校准](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r58/report.md)|79.25|49.12|30.13|6.25|48.75|72.57|+7.71|13.54|
|[r59 时域和功放通道相关性](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r59/report.md)|77.64|48.40|29.25|6.97|57.29|76.53|+1.67|13.75|
|[r60 持续放行复核](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r60/report.md)|75.88|47.52|28.37|7.85|61.25|75.03|+0.21|13.75|
|[r61 整库非负重构](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r61/report.md)|74.76|46.71|28.04|8.65|59.17|74.33|+4.58|12.92|
|[r62 逐设备条件证据](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r62/report.md)|75.80|47.52|28.29|7.85|63.13|77.08|−0.83|13.96|
|[r63 交叉证据强度](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r63/report.md)|74.84|46.55|28.29|8.81|53.96|73.94|+3.54|10.00|
|[r64 跨设备证据强度](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/report.md)|76.28|47.20|29.09|8.17|56.46|73.94|+1.25|13.33|
|[r65 模板响应一致性](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r65/report.md)|74.36|46.79|27.56|8.57|64.58|77.31|0.00|14.79|
|[r66 模板偏好校正](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r66/report.md)|76.28|47.52|28.77|7.85|60.63|77.01|−1.04|13.75|
|[r67 登记位移估计](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r67/report.md)|74.04|46.63|27.40|8.73|64.17|77.09|+1.46|15.21|
|[r68 单条支持影响](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/report.md)|72.84|45.11|27.72|10.26|65.21|76.51|+1.67|13.54|
|[r69 模板配对效应](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r69/report.md)|77.32|48.24|29.09|7.13|59.58|76.56|+0.42|14.79|

r03 显示了较多成功身份转换，但首次注册后固定未知误收新增 120 条、只纠回 7 条。r06 提供了相对稳定的扩张控制。r08 的单独全库判别对照中，增加源端未知后，末阶段 AUROC 在原始和双路分别提高 4.94、3.39 个百分点。结合动态约束后，双路却净少拒识 33 条未知，提示训练时已知的辅助分布和未来陌生设备仍有差距。这些是开发观测，后续研究需重新预登记。

## 数据、复现和协作

- 主面板为留出的 RX 1-20，3 月 8 日 5-shot，3 月 15 日和 23 日各 24 条/设备，36 台设备共 1728 条查询。6 台原始、20 台按 5/5/10 依次注册、10 台全程未知。独立 RX 24-12 仅提供近邻参考。真值在全预测固定后由评分器接入。
- 原始受扰和双路恢复共享同一观测。DURA v1.0、PAMF 三视图 2026092701 和原 R42 的来源及权限见 [r02](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r02/report.md)。第一个 r01 在无交集 compact 文件处理时退出，未产生预测，修复后按同一矩阵新建 r02。
- 实现位于独立分支 `codex/osr-20261226` 的 `experiments/osr/`。每个运行的代码提交、配置、命令和输出位置见对应 experiment.json。实际状态在 N607 项目 runs 和本机 local_artifacts 对应运行的 raw、dura 子目录，模型与逐记录预测均不提交。各阶段以当前合法支持形成新状态，使用对应版本的 load 和 verify_one。R20 联测额外需要 r06 的原分差，新增门控计时不包含其计算。
- 当前证据为同一开发接收机、一个基座种子、一种 5-shot 注册顺序。计入更多模型行或视图不会增加独立样本量。多接收机、多种子、注册顺序、支持数和独立正式验收仍有缺项。

## r09 对辅助设备池偏差的独立检验

[r09 评测](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r09/report.md) 复用 r08 的原始权重。在同一源接收机上，追加 420 条训练未见发射机信号，和同日的 288 条辅助池记录比较。r08 exposed 在双路输入上的两组拒识率分别为 5.71% 与 69.44%，AUROC 分别为 83.37% 与 94.22%。无辅助对照的两组 AUROC 为 73.32% 与 81.25%。额外训练改善了未见设备的排序，但工作点上仍大量放行。

以匿名辅助总体和已知类内噪声的差异学习投影后，r09 outside_quality 在双路径的三台留出源设备中仅拒绝 24.52%，对辅助记录却拒绝了 83.33%。转入 RX 1-20 星地 26 类后，动态主版已知接收 91.51%、错误接收 37.90%、未知拒识 14.79%、正确损失 3.13 个百分点。噪声和设备间方差的差异受负例分布影响。此后源端检验应分开报告已见辅助记录与独立发射机。

## r10 同一探针删除不同注册设备

[r10 条件分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r10/report.md) 保持 R42 提名不变，使用双层留样学习同规模注册库的接收证据。DURA 26 类时门控版接收已知 87.50%，其中占全部已知 51.44% 的记录认对，36.06% 错认。未知拒识 39.38%，损失 5.29 个百分点。相对全局重算多拒绝 108 条未知，代价是另拒绝 52 条原本认对的已知。

原宏权重下，若闭集认对比例为 B，正确损失 ≤0.02 要求认对组接收率 ≥1−0.02/B，已知总接收 ≥0.90 则要求错认组接收率 ≥max(0,1−0.10/(1−B))。分别乘 0.90 得到两组与未知比较的必要 AUROC。26 类 DURA 主版认对组实测 70.56%，要求 86.83%，错认组为 58.75%，要求 69.20%。本轮 64 个工作点没有任何一个同时通过两项必要检查。[条件分解表](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r10/results/triage.csv)。

## r11 频偏和留段预测

[r11 结果](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r11/report.md) 显示，单包估计的频偏可补充身份信息。加入频偏，原始受扰路径的独立源设备 AUROC 从 84.80% 到 88.33%，DURA 从 78.32% 到 83.11%。三台设备六个配对方向均提高。再引入前导码早段拟合、晚段预测的残差，DURA 仅升至 83.18%，增量集中在一台设备。三台独立未知仅拒对 18/420 条。[逐设备分析](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r11/results/held_tx.csv)。

DURA 开发 26 类的残差增量为净多接对 4 条、净多拒对 2 条。主版后三次注册中，首次全程未知误收增加 10.83 个百分点，后两次各下降 2.50 个百分点。末轮没有新增全程未知误收，但新身份转换联合成功仅 5.21%。相同设备上的多轮比较都属于开发证据，当前 640 个总体工作点均未同时通过 P0。

## r12 频偏漂移与库规模

[同条信号的碰撞记录](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r12/results/collision.csv) 显示，DURA 路径下，全程未知的 480 条记录中，频偏同时落入至少两台设备预测范围的数量从 187 增至 455 条。末阶段已知和未知多邻居比例分别为 96.71% 和 94.79%。主版按频率加权各类身份匹配分后，DURA 26 类接收 89.34%，拒识 27.92%，正确损失 4.09 个百分点。相对频偏与神经匹配的一致性仍不足以判断成员资格。

[第 12 轮对照](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r12/report.md) 中，在估计准入界时去掉探针的真类，DURA 26 类 AUROC 达 71.55%，代价是多误拒 88 条本可正确接收的已知。旧六类正确接收率未变，历史新增从 55.21% 降至 43.96%，本批从 44.17% 降至 37.08%。动态规则需排除单纯偏向早注册设备造成的表观收益。

## r13 逆序重建和局部极值

在[局部尾部与经验秩实验](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r13/report.md)中，所有支持合法到齐后保持前六类，将后 20 台的顺序反转再分批注册。原始和 DURA 两路各 8 个规则对 1728 条终态查询均为零改判。该结果限于同一最终支持集合、同一 R42 提名，未测逆序下的早期表现。

DURA 26 类下，主版局部归一较 r12 删真类准入净增加 133 条正确接收和 158 条未知误收。与本轮相同折数的未归一对照相比，认对组 AUROC 略升，但错认组从 62.58% 到 54.28%。极值对照在末阶段拒对 92.08% 的未知，仅接收 13.14% 已知，正确损失 43.59 个百分点。共 12 轮、768 个总体工作点，未有一项同时满足三项 P0 条件。

## r14 将频偏与身份表征分开

[频移响应实验](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r14/report.md) 在独立拒识分支对同一波形去频偏，另施加 ±6103.52 Hz 的对称偏移。DURA 26 类去偏后，真设备胜过频偏最近错误设备的比例由 75.88% 提高至 78.77%，全体已知与未知的 AUROC 却由 68.20% 降至 52.99%。原始受扰路径的最近错类胜率由 75.96% 降至 74.20%。用频偏挑选对手会强化依赖频偏的模型所面对的困难，未见跨路径一致的去偏收益。

DURA 下，动态主版相对去偏加显式频偏的动态对照，认对组 AUROC 提高 3.74 个百分点，错认组下降 5.44 个百分点，净多拒对 25 条未知且少接对 9 条已知。未满足预设主检验。四次冻结 PAMF 前向的成本偏高。[逐阶段频偏最近错误设备对照](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r14/results/rivals.csv)。

## r15 频偏困难负例

[困难负例对照](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r15/report.md) 在两路复现了 r14 的原始加频偏基线，全部冻结决定相同。DURA 26 类把双表征训练中的均匀错配改成只取频偏最近错类，真设备对最近错类的胜率从 73.96% 升至 81.89%，其全库第一名比例从 52.32% 降至 46.79%。仅在特定对手上改善的模型可能更难拒绝库外设备。

平滑加权后再修正负例分布，DURA 26 类动态版已知接收 91.35%、正确接收 53.29%、错误接收 38.06%、未知拒识 33.54%。相对未加权双表征净多接对 9 条，同时多误收 20 条未知。单包中位 269.04 ms，上一轮为 540.70 ms，两次测量均在共享卡上。后续需要验证相同信号经恢复前后是否存在可以互补的身份信息。[频偏近邻与全库结果](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r15/results/rivals.csv)。

## r16 双路同包验证

[同包双路实验](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r16/report.md) 的两行只切换 R42 提名，同一验证分和时延共用。26 类时，两路各自的固定判定同时放行 322/480 条未知、同时拒绝 56 条，仅原始放行 72 条、仅恢复放行 30 条。以 DURA 提名为准，在已知接收 ≥90% 且正确损失 ≤2 个百分点时，16 种二值组合的实测拒识上限 26.67%，允许随机接受也只有 30.35%。这个界仅约束两项固定二值输出，详见[四组计数](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r16/results/overlap.csv)与[线性规划上限](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r16/results/bounds.csv)。

保留连续匹配特征联合拟合后，26 类 DURA 全局对照已知接收 93.35%、未知拒识 31.46%、正确损失 1.68 个百分点。动态主版加入了恢复变化方向，未知拒识 40.83%，但已知接收 86.70%，损失 4.65 个百分点。变化方向在独立源设备的 AUROC 低于普通联合匹配。两条路径具有部分互补性，阈值化前的信息仍需保留。

## r17 按单包和支持质量分配双路权重

[质量融合实验](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r17/report.md) 采用四个互斥接收机折训练权重，实际 26 类时，已知和未知的 DURA 平均权重达 96.29% 和 96.09%。相对固定权重，DURA 提名净多接对 2 条，多误收 9 条未知。两个单路对照都放行的 322 条未知仍有 299 条通过。相对于 r16 动态主版，本轮多接对 32 条已知，代价为多收 47 条错认和 37 条未知。主检验未通过。

[核正配对表](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r17/results/pairs.corrected.csv) 的 24 个跨轮新增误收数已按冻结预测[独立重计](../automation_reports/CV-SincNet/20261226-phase2-osr-pair-recount-wisig-s2026092701-r01/report.md)，其余 112 行及总体指标保持。首批注册令固定未知误收净增加 84 条，后两批合计纠回净 24 条。仍需解决两种视图共同误收的设备及首批注册后的大幅扩张。

## r18 在源端挑选两路都易误收的负例

[等预算配对](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r18/report.md) 按每个训练 RX 的留折匹配分给困难错配加权。匿名辅助记录拒识率从 40.28% 升至 57.64%，但训练未见的三台源设备 AUROC 从 91.98% 降至 89.71%。26 类开发面板中，r16 两个单路验证器共同误收的 322 条记录里，加权后依然放行 301 条，均匀训练放行 300 条。其余记录中误收净增加 32 条。

首批 5 台设备注册时，全程未知误收增加 87 条、纠回 13 条。仅 1-10、16-16、7-14 三台未知就净增 84 条，其余七台合计净减 10 条。另两台未知在扩库前后一直全部通过。下一阶段分别测量原始误收和新增设备的局部边界扩张。[逐设备分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r18/results/shared.csv)。

## r19 约束每次注册后新增的误收

[按历史边界重放](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r19/report.md) 让旧类探针在它自己的设备缺席时模拟未知。支持侧三次实际放行 0、1、1 条，均符合预设预算。跨日 480 条固定未知中的新增误收却达到 26、25、0 条，纠回 25、8、14 条。首次净增从原动态的 10.00 降到 0.21 个百分点，DURA 联合成功率从 31.67% 降至 22.92%。第二步有 24 条新增误收来自同一台未知设备，净增 3.54 个百分点。末轮误收的 249 条全部在上一步就已被接收。

单包分数的末轮 AUROC 为 70.59%，低于双 90% 的必要下界。后续须检验可在注册之前就识别持续误收的新证据，并保留动态更新匹配对照。[转移记录](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r19/results/openings.csv) · [新增身份归属](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r19/results/claims.csv)。

## r20 双向邻域校正对持续误收的影响

[第 20 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r20/report.md) 冻结了原 R42 提名。原动态、只校正查询、只校正模板、双侧校正的 26 类 AUROC 分别为 68.31%、66.10%、65.88%、61.00%。动态双侧校正拦下 r19 持续误收中的 28 条，在 r19 已经拒绝的 231 条中又放行 79 条。与同轮原动态相比，支持相似度高的半数模板下净少误收 16 条，另一半净多误收 26 条。整体净多误收 10 条，同时 DURA 少接对 50 条。当前证据不支持用邻域扣除替换绝对匹配分。[分组数据](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r20/results/persistent.csv)。

以上为历史 R42 与 R20 配对记录。后续域适应和增量学习按用户指定使用 SCALR R17，独立建立开集基准。

## r21 独立拒识与 R17B

[本轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r21/report.md) 将拒识和两条提名完全分开执行。无提名、原始和恢复提名、倒序分类器身份列，55296 个分数逐值相同。26 类时 939 条提名改变，恢复路径净多接对 101 条已知。独立拒识的已知接收为 81.57%，未知拒识为 48.125%。恢复提名时关闭拒识认对 691 条，启用后认对 593 条、错认 425 条，正确损失 7.85 个百分点。独立性通过，P0 未通过。

后续拒识研发固定自己的输入空间和注册状态。已发布的 R17B 周期内直接复用同一批次的提名产物，仅在更换域适应或增量模块时重新生成该侧提名。详见 [独立接口和状态说明](OSR_STANDALONE_20261226.md)。

## r22 带边功率和四频点相位

[独立短训练字段验证](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r22/report.md) 使用原 R17B 提名，展开从占用频点、带边功率到 170 组四频点相位的递进消融。26 类时相对 r21 主版，在 249 条原有误收中纠回 41 条，又误收 5 条。拒识率增加 7.50 个百分点，但恢复提名同时少接对 36 条。末轮 AUROC 为 71.05%，源端三台独立设备 AUROC 从 91.33% 降至 90.35%。同一证据直接做全局判定时，恢复提名正确损失为 1.60 个百分点，未知拒识只有 31.04%。

在冻结恢复提名认对和错认的已知子集上，四频点重放相对四频点全局，前者的条件 AUROC 下降 2.70 个百分点，后者提高 5.59 个百分点。两组都未达到必要下界。新增证据对难例有局部作用，当前注册边界代价仍过高。[逐设备配对](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r22/results/retention.csv) · [分组面积](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r22/results/triage.csv)。

## r23 首次注册误拒与新设备保护

[按注册历程归因](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r23/report.md) 表明，在 r22 相对同特征全局判定多拒掉的 114 条正确提名中，107 条被首次准入界拦下，只有 1 条在获准后丢失。r23 主版在新增支持上同时约束真设备误拒，使末轮恢复提名净多接对 62 条，三次联合成功合计从 166/960 增至 196/960。代价是全程未知净多误收 35 条，首次和第二次扩库均超限。

单设备竞争赔率对照 peak_event 仍优先限制模拟未知。它在 26 类恢复提名下比 r22 主版净多接对 43 条，净多误收 7 条。三次联合成功 199/960，AUROC 73.49%。第二次注册的真实固定未知净增 13/480，尚未守住 2 个百分点。该结果来自预设对照，保留主版失败结论。[首次误拒分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r23/results/entry.csv) · [支持预算](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r23/results/support_budget.csv)。

在四频点全局边界和原有保留规则固定时，全部新增放行关闭也有 181/480 条未知从最初六类开始全程通过。末轮拒识的理论上限在该面板为 62.29%，达到 90% 至少还需纠回其中 133 条。[逐设备上限与证明](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r23/report.md#历史保留规则的经验上限)。

## r24 扩库后复核原有身份

[同一旧赢家复核](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r24/report.md) 固定 r23 的单设备准入。主版在旧赢家当前赔率和赔率变化均异常时才撤销，181 条全程未知误收仅纠回 1 条，恢复路径少接对 13 条。末轮 AUROC 由 73.49% 升至 75.03%，受约束的经验拒识上限从 28.96% 降至 27.71%。单独按当前竞争分复核纠回 26 条持续误收，同时误拒 59 条正确提名。

这 59 条中有 48 条来自刚加入的十台设备，40 条的真设备已经是独立验证器首选。原身份的匹配证据在扩库后变弱，可能意味着新注册身份提供了更好的解释，需要单独检验身份交接。[撤销分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r24/results/revocations.csv) · [新旧赢家](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r24/results/new_winners.csv)。

## r25 新设备接替旧身份

[注册身份交接](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r25/report.md) 固定 r24 当前竞争分复核，要求同包两套匹配证据均将同一台本批设备排到首位，并通过新设备支持校准。相对撤销后不交接，恢复提名末批挽回 31/48 条，所有已知多接对 36 条。代价是重新放行 20 条固定未知，超过允许的 9 条。历史重放相对即时交接只多接对 2 条、增加 1 条未知误收。

末轮额外放行的 20 条未知都来自原来全程通过的 181 条。相比未撤销准入，只剩 6 条持续误收被纠回。三批注册前拒绝且注册后正确接收合计 202/960，相比不交接的 201/960 只提高 1 条。单靠交接规则仍难区分新身份及其相似未知。[交接明细](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r25/results/handover.csv)。

## r26 同包等长度时间窗的独立匹配

[三种等预算窗口消融](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r26/report.md) 分别用首段、中段、末段的 20 点复残差补充四频点证据。首段动态版相对 r23 单设备准入，在 6 类先净少误收 18 条固定未知，到 26 类反而净多误收 3 条。末轮 AUROC 72.85%，低于 73.49% 基准。三处时间窗未产生稳定的跨日提升。

在 480 条全程未知中，200 条在 26 类时被四个动态方案共同误收，164 条从初始到末轮始终被四版同时接受。后者中还有 143 条的四版末轮验证首选一致。11-20 与 1-12 分别有 26 和 25 条共同指向 1-19。仅把当前四种二元结果求交，末轮拒识仍只有 58.33%。[逐设备交集](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r26/results/overlap.csv)。

## r27 交错周期自监督

[同包与跨日对照](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r27/report.md) 将匿名源信号与六类训练信号按等预算混合。同包区分 AUROC 87.69%，跨包同日身份 61.48%，跨日身份 59.54%。26 类下 R17B 双路共用拒识，主版已知接收 82.21%、未知拒识 51.67%、恢复正确损失 6.01 个百分点，排序 73.54%。相对原准入多接对 16 条，未知多放行 12 条。r26 四版全程共同误收的 164 条仍全被放行。详见 [跨日配对](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r27/results/similarity.csv) 和 [同批误收](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r27/results/common.csv)。

## r28 同日与跨日身份配对

[等预算多包训练](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r28/report.md) 纠回 164 条全程共同误收中的 30 条，净少误收 22 条，同时丢掉 96 条已知正确接收。26 类 C 62.98%、R 58.75%、恢复正确损失 14.98 个百分点，AUROC 65.14%。[三台未见设备的跨日验证](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r28/results/similarity.csv) 从同日训练 78.85% 降至跨日训练 74.16%。末轮注册时就可见准入规则拒掉 12 条合格新增支持正例中的 8 条，原基准为 13 条中的 1 条。

## r29 注册时的匹配分校准

[注册校准](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r29/report.md) 为每批新模板拟合非负仿射系数，保留所有旧映射。相对跨日版，末批联合成功从 19/480 增至 55/480。相对原四频点动态边界，未知净少误收 18 条，净少接对 25/1248，额外损失 2.0032 个百分点，超过预设上限。主版 26 类 C 75.88%、R 57.92%、恢复正确损失 9.29 个百分点，AUROC 72.26%，低于仅校准单分数的 72.69%。[权重及预算](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r29/results/calibration.csv) 可直接核对支持误伤。

## r30 双训练字段及分批排序

[两段激励投影](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r30/report.md) 分别对齐原始和恢复时窗，拟合共享线性响应，测试镜像与带内三阶扰动。26 类主版已知接收 78.53%、未知拒识 53.96%、正确损失 8.09 个百分点，AUROC 72.15%。[固定群体分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r30/results/fixed_auc.csv) 表明原始六类对固定未知的 AUROC 从 86.43% 降到 85.11%，末轮前 16 类仍有 78.69%，末批十类仅 61.69%。这一差距需要同时检查次序和设备本身。

## r31 真实注册与虚拟轮换

[26 台设备各轮换 26 个位置](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r31/report.md) 发现 22 台在虚拟初始组的排序优于虚拟末组，平均相差 9.18 个百分点。实际末批十台轮换到首组时只有 70.82%，仍比原始六类位于首组时低 12.36 个百分点。固定 R17B 和四频点比较量，保护版末轮 C 87.58%、R 40.00%、恢复正确损失 4.01 个百分点。比实际顺序多接对 41 条，同时多误收 68 条。[同一设备逐位置对照](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r31/results/position.csv) 拆分了批次与设备差异。

## r32 虚拟提前与移除赢家

[配对移除实验](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r32/report.md) 在 26 类下已知接收 82.45%、未知拒识 48.75%、恢复正确损失 6.41 个百分点。相对实际顺序多接对 11 条、多错认 15 条、多误收 26 条未知。末轮额外误收有 21 条经同一个注册模板进入，均始于 16 类阶段。详见 [来源表](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r32/results/origin.csv)。

## r33 模板端点复核

[主版端点复核](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r33/report.md) 在 26 类下已知接收 63.62%、未知拒识 59.38%、恢复正确损失 12.50 个百分点。相对 r32 纠回 51 条原有误收，额外的 26 条仍全部放行，已知正确接收减少 76 条。7 台支持正负完全分开的模板贡献了 53 条正确接收损失。详见 [分组追溯](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r33/results/endpoint_trace.csv)。

## r34 日内和跨日精度矩阵

[四个源接收机交叉拟合](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r34/report.md) 给原始和恢复的 16 个原生分支估计波动方向。末批十类 AUROC 从 63.64% 到 64.31%，联合成功 56→65，但前 16 类的排序下降。末轮比原四频点竞争准入多接对 14 条，净多误收 10 条。C 82.13%、R 52.08%、恢复正确损失 6.17 个百分点。[分批排序](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r34/results/fixed_auc.csv) 和 [三台未见设备](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r34/results/held_tx.csv) 分列。

## 现有 112 列分数的单调组合上限

[第 34 轮后的冲突图分析](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r34/report.md) 在所有已完成的 R17B 开集联测上比较同一条记录的 112 列拒识裕量，含重复对照。若一条未知在所有列上都高于或等于某条已知，任何逐列单调不减的共同接收规则都至少会错一条。26 类时发现 234 对互不相交的冲突，双 90% 最多容许 124 条已知误拒加 48 条未知误收。即使暂不考虑正确损失，错误数也已超限。

加入正确损失约束并按提名正确性加权后，原始路径至少误收 123/480，DURA 路径至少误收 129/480。全部四阶段均排除了只对现有裕量作单调组合即可通过 P0 的可能。该结论只针对这组冻结输出和当前开发面板，新的匹配向量、额外特征和其他数据仍需验证。[整数证据与流量权重](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r34/results/dominance.csv) · [复算程序](../tools/osr_dominance.py)

## r35 参考设备的相对响应

[直接证据和相对响应联合](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r35/report.md) 在 26 类下已知接收 78.37%、未知拒识 57.29%、正确损失 9.21 个百分点。AUROC 从原四频点动态基准 73.49% 到 75.71%，末批十台从 63.64% 到 69.35%。但在注册前这十台的排序已从 54.65% 到 60.09%，[注册引起的增量](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r35/results/registration_gain.csv) 只从 9.00 到 9.26 个百分点。仅相对证据在末轮令 15779 个历史冲突中的 9685 个顺序翻转，冻结点两端均判对的有 2847 个。联合模型的相应数字只有 599 和 70。[具体冲突变化](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r35/results/conflicts.csv)。

[更充分的整数权重核验](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r35/results/dual.csv) 将 112 列旧分数的 26 类恢复提名必要误收下界从 129 条加强到 134 条。加入本轮八列后降为 52 条，仍超过 48 条限额。这个数是满足两项已知约束时共同单调规则的证明下界，当前联合版实际误收 205 条。

## r36 响应水平与形状

[对 47 项参考响应分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r36/report.md) 后，中心化版末轮已知接收 77.48%、未知拒识 59.17%、正确损失 9.05 个百分点。相对 r35 恢复路少误收 9 条，净多接对 2 条，全库 AUROC 低 1.13 个百分点。平均偏移版的末批入库排序增量 10.51，中心化版 9.29 个百分点。[全部 128 列的冲突下界](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r36/results/dual.csv) 仍排除恢复提名下 26 类单调组合达标。

## r37 成对排序与持续误收

[第 37 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r37/report.md) 保留 r35 的 95 维证据，只将负匹配在同接收机与同日内互换。同模板与同探针版在末批注册后分别提升 8.82、8.14 个百分点，均低于 r35 的 9.26 个百分点。主版 26 类 AUROC 75.45%，已知接收 78.85%，未知拒识 56.88%，恢复正确接收损失 8.89 个百分点。历次共同误收仍有 143 条，其中 105 条集中在三台设备。增加本轮八列后，末轮支配冲突从 4654 降至 4648，满足两项已知约束的单调组合仍至少误收 52/480。该边界只约束已有分数。下一步直接检验支持集与单条信号之间不同的物理匹配证据。

## r38 双通道交叉关系与留出字段

[第 38 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r38/report.md) 在短字段同时为两条信号拟合滤波器，再用留出的 24 点检验。DURA 支持中，五抽头比单抽头的同设备中位误差下降约 25%，异设备下降约 59%，同一探针选对本机的概率从 75.74% 降至 70.31%。五抽头联测末轮已知接收 77.08%，未知拒识 58.13%，恢复正确接收损失 9.46 个百分点。相比 r35 联合版，三次注册联合成功从 181 增至 192 条，末轮 AUROC 从 75.71% 降至 75.36%。加入本轮八列后，末轮 144 列单调组合的未知误收下界仍为 52/480。下一步应检验将不同支持间的信道变化限制在训练设备确实跨日波动的方向，保留单条探针与特定模板之间的稳定差异。

## r39 同一组支持的跨段预测与模板竞争

[第 39 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r39/report.md) 验证五条支持共用系数的跨段预测。同日 DURA 长字段独立重建的同探针排序为 89.17%，跨段预测为 83.08%，相位对齐后错配为 76.91%。跨日联测主版在末轮已知接收 75.00%，未知拒识 58.13%，恢复正确损失 10.42 个百分点。三次注册联合成功 196/960，末轮 AUROC 75.08%。

[按模板数分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r39/results/gallery_auc.csv) 固定每条已知记录的真实列，枚举其余列组合的概率。仅与真实模板比较的配对胜率为 93.64%，让未知取 26 列最高分后，真实分胜率降至 55.51%，末批十台更低至 46.88%。双方都取最大值时 AUROC 68.59%，其中 25.43 个百分点依赖已知探针在其他模板上的高分。此为完整库冻结分数的诊断，不代表按真实顺序注册所得指标。后续重点检验模板竞争的影响。

## r40 同一探针上的多模板竞争

[第 40 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r40/report.md) 将源端的五个负例作为一组训练。按探针分组后，真实模板胜未知最高分概率从 r35 的 56.00% 增至 56.27%，末轮 AUROC 从 75.71% 降至 74.30%。末轮已知接收 77.72%，未知拒识 55.42%，恢复正确接收损失 9.13 个百分点。新增八列未消除 r39 剩余的 4633 对支配冲突。

[模板间误匹配依赖](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r40/results/dependence.csv) 显示，固定每个已知真实分，按各模板独立抽取未知估算的胜率为 49.87%，让所有模板共用同一未知信号的实际胜率为 56.27%。在未知有至少一个模板追平或超过真实分的比较中，平均触发 3.84 台。下一步检验在注册时用支持内留一设备的完整分数向量，区分孤立峰与多个模板共同给出的高分。

## r41 条件残差与六场景的共同下界

[第 41 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r41/report.md) 从注册支持估计误匹配的联合分布。条件校正使末轮模板相关系数均方根从 0.487 降至 0.261，但真实分胜未知最高分的概率从 51.20% 降至 41.97%。边际版 70.00% 的拒识对应 65.54% 已知接收和 16.51 个百分点的恢复正确损失。主版未知拒识 42.29%，已知接收 70.43%，恢复正确损失 12.18 个百分点。去相关过程同时削弱了真实模板的身份信息。

[总体与六场景共同约束](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r41/results/scene_bound.csv) 以整数流核验每项允许错误率。在 6 和 11 类，R17B 恢复路的最坏约束比例下界分别为 1.33528 和 1.00914。第 21 至 41 轮的 168 列冻结分数在早期仍排除单调组合达标，16 和 26 类证据不足。按六场景与总体重新核对全部 9,408 个工作点切片，未发现三指标同时通过的记录。旧数据与原摘要保留，后续 P0 开发摘要同时核验六场景与总体。

## r42 整组响应匹配

[第 42 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r42/report.md) 保留每台设备对整个注册库的响应方向。白化后的末轮竞争胜率 45.56%，高于 r41 的条件残差 41.97%，低于普通投影的 54.24%。主版动态 AUROC 为 69.24%，较四频点动态版少误收 31 条未知，同时少接对 107 条已知。白化和普通投影的末轮恢复正确接收损失分别为 15.87、18.99 个百分点。

[六场景联合下界](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r42/results/scene_bound.csv) 表明，加入八列后，26 类支配冲突从 2193 降至 1782。六类恢复路最低的最坏错误率比例下界仍为 1.33528，十一类为 1.00498，当前 176 列分数的单调组合在这两个阶段仍被排除。独立核对全部 9856 个工作点切片，结果与更新后的 P0 摘要一致。新方法需要在初始注册阶段加强困难场景的单包身份证据。

## r43 短训练字段相位变化

[第 43 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r43/report.md) 比较七周期十二个占用频点的有符号与偶对称相位轨迹。六类低档城市上主版 AUROC 73.47%，较原四频点下降 1.57 个百分点。逐台删除任何已知或未知的评分记录后差值仍为负。六类恢复波形上，按时延变化解释的绝对斜率中位数为 146.45 ppm，残差给出的名义标准误中位数 165.56 ppm。短窗斜率的可重复性有限。

偶对称对照末轮 AUROC 为 75.82%，相对联合版高 0.11 个百分点，逐设备剔除时差值可变号。主版未知拒识 58.75%，恢复正确接收损失 10.90 个百分点。184 列共同判定的六类和十一类恢复路场景联合下界仍大于 1。下一步验证能否用单包内可重复的统计量，区分由噪声导致的不稳定和设备间的真实差异。

## r44 重复测量修正

[第 44 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r44/report.md) 在六类低仰角城市信道上得到 74.04% 的 AUROC，比不修正高 0.254 个百分点，剔除任一台已知或未知后仍为正。原四频点为 75.05%。两项已知约束下，修正后的拒识上限从 24.31% 降至 20.85%。末轮主版已知接收 78.53%，未知拒识 58.125%，恢复正确接收损失 9.13 个百分点。固定未知误收的三次净变化均在 2 个百分点以内，但设备 11-20 全部 48 条仍被误收。

六类恢复信号的占用频点互谱中，两组平均偏移占总修正量 63.19%。用同组差分抵消固定偏移后，异机负距离从 91.47% 降至 13.33%，同机排序胜率却从 61.33% 降至 50.67%。这一支持侧诊断提示应检查设备间差异在跨日和强干扰下能否稳定重现。192 列单调组合的冲突仍在，P0 未通过。

## r45 镜像三阶差分和阶段复盘

[第 45 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r45/report.md) 的专用镜像半和在 RX8 三台未见设备上的独立跨日 AUROC 为原始 50.56%、恢复 50.79%，落后于半差。末轮组合排序半和为 75.51%，半差为 76.07%。半差较 r35 的增幅在逐台剔除后仍为正，然而六类低仰角城市的排序下降，末批十台的注册净增也低于 r35。200 列累计对照仍无 P0 通过项。

**保留可复验的做法。** 按 r21 把提名与成员判定分开，用 r23 的全局与动态配对核对先拒后认，对 r35、r44 和 r45 固定同一批新增设备和全程未知。全库 AUROC、真实模板胜过未知所有模板的概率和每轮误收增量分别报告。

**终止缺少证据的推断。** r41 降低了模板相关性却损失真模板排序。r44 消除共同偏移后负距离减少，辨别能力也下降。r45 的镜像项与半周期回波存在物理歧义。后续优先验证跨接收机和跨波形可重复的证据。WiSig 的 12 个特定频点仅作专用对照，LoRa 单独登记。

## 通用波形试验与研发流程改进

[双波形首轮](../automation_reports/CV-SincNet/20261226-phase2-osr-shared-waveform-s2026092701-r01/report.md) 和 [第二轮](../automation_reports/CV-SincNet/20261226-phase2-osr-shared-waveform-s2026092701-r02/report.md) 均在两侧合法 L_s 内独立评估。LoRa Full 的两个接收机以 2→4→6→8 扩库，WiSig G10 用 2→4，均有两台全程未知。与主线 6→11→16→26 的 R17B 联测分列。

- 保留单包输入、支持登记和外部身份提名分离。一次提取的只读特征可用于多阶段判定。两轮共有的 49920 个对照分完全一致。
- 在新增支持和旧设备模拟负例上同时检查准入。首轮 LoRa 准入条件仅靠旧设备设置，在 60 次新设备留一检查中全部关闭。加入新旧模板距离优势与正例分位数后，真实先拒后收达到 11/960，仍比单纯尺度校正的 48/960 少。最差方向的固定未知误收增加 17.5 个百分点。
- 绝对误收、误收增量、先拒后收和之前已被误收的当批信号分别计算。LoRa 主版新增当批接收为 778/960，其中 767 次在注册前已接收。动态准入作用远低于单看入库后接收数的印象。
- 保留模板缓存。同版交替启停实测，两个 LoRa 接收机的中位耗时比为 5.24 和 4.66，另占 3096576 字节内存。第 45 轮把七项可独立执行的统计并行后，墙钟耗时 30.37 秒。每轮继续以预登记矩阵独立评分。

[通用包用法](OSR_FRAME_QUICKSTART.md) · [两侧与各接收方向](../automation_reports/CV-SincNet/20261226-phase2-osr-shared-waveform-s2026092701-r02/compare.html) · [真实转移](../automation_reports/CV-SincNet/20261226-phase2-osr-shared-waveform-s2026092701-r02/results/conversion.csv)

## r46 周期相干度与复相位

[第 46 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r46/report.md) 只研究 WiSig，保留原始与 DURA 双路、冻结的 R17B 提名和独立拒识。复相关比相干模长在六类低仰角城市场景的 AUROC 高 0.231 个百分点，末轮低 0.223 个百分点。逐台剔除后两个方向均稳定。末轮复相关净多接对 5 条已知，同时多误收 6 条未知。单包质量加权相位没有解决扩库误收。

RX8 恢复后的相位曲率在六台已知设备上跨日排序为 73.27%，在三台未见上仅 54.52%。方法比较要直接检查未见设备。基础特征按角色复用后，本次 1728 条查询的特征前向用时 1.64 秒，前一轮 11.51 秒。两次共享卡负载和新增算法有所不同。完整单包时延另列。当前 208 列的总体和各场景检查仍无 P0 通过项。

## r47 从参考设备估计特征可靠度

[第 47 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r47/report.md) 以当前注册库首批支持中的其他设备为参考中心，比较等权和逐坐标加权。末轮动态 AUROC 为 77.13% 和 76.83%。相对 r35，等权方案净多接对 39 条已知、多误收 7 条未知，三批实际先拒后接对却从 181 降至 152。预登记加权版的固定未知误收为 245、222、217、215 条，已知宏接收 81.97%、未知宏拒识 55.21%、恢复路正确接收损失 6.57 个百分点。

六类低仰角城市比 r35 低 1.61 个百分点。累计 216 列的场景约束在 11 类时连续松弛已不足以排除单调组合达标，但按二元判定补充整条记录约束后，恢复路的可行性证书为 10247311/10000000，再次排除。结论限于当前面板和分数集合。

## r48 只传地面均值时还剩多少区分能力

[四阶段联测](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r48/report.md)使用已有 PAMF 和 DURA，地面只提供原始受扰和恢复两路共 16 个分支均值。4288 个 FP32 数的净载荷为 17152 字节，文件为 18028 字节。设备中心全部来自星上 5-shot 支持。另做零额外地面统计的对照，固定首批 30 条支持的公共均值。两个版本都只存中心、半径和必要元数据。

26 类时，地面均值相对星上均值多拒对 73/480 条未知，少正确接收 99/1248 条已知，AUROC 从 55.49% 升至 58.04%。6 类低仰角城市反降至 48.35%。最近邻距离上界解决了原半径全收的问题，但 26 类时 24 台的半径被收紧，误拒太多，恢复路正确损失达 28.21 个百分点。最后一轮固定未知误收净增 2.92 个百分点，近邻拒识 83.33%。动态更新和压缩通过功能验证，P0 未通过。

四阶段合计只有 115/960 条未来注册查询同时满足注册前拒绝、注册后正确接收。进一步研发保留只传聚合统计的限制，检验能否使用已有冻结的同机与异机比较参数改善跨日区分。单纯压缩等权中心的效果不足。各阶段的传输和常驻状态见[存储表](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r48/results/memory.csv)与[独立小包说明](OSR_WISIG_COMPACT.md)。

## r49 重估旧库边界会放行谁

[第 49 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r49/report.md)只使用冻结参数和合法目标登记支持，在 32 个分支分别估计类内协方差。末轮，原恢复路八个原生分支的同日留一胜率从 47.31% 提升到 57.40%，跨日开集 AUROC 却从 77.13% 降至 73.20%。逐台剔除已知或未知设备均未改变下降方向。预设排序假设失败。

新类先拒后正确接收从等权版的 152/960 提高到 203/960。三个阶段全程未知由拒转收分别有 16、24、17 条，其中 16、9、17 条在当前特征空间重估旧库后就能通过，另外 0、15、0 条依靠新增模板准入。11→16 类固定未知误收率净增 3.96 个百分点，超过 2 个百分点。后续需分别限制旧库放宽与本批准入，保留新身份接收能力。[逐设备分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r49/results/openings.csv)和[同日支持检查](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r49/results/support_wccn.csv)。

## r50 旧库重估后只让有新增证据的包重新通过

[跨版本准入](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r50/report.md)在当前判断外，再要求此前版本已经接收或本批设备独立满足胜出和准入条件。每次从当前单包重放旧版本，不保存查询历史。三次注册固定未知新增误收从 57 降至 16 次，减少 71.93%。本批先拒后正确接收从 203 变为 200 次，188 次共同成功、12 次新获、15 次丢失。

末轮未知拒识从 59.17% 提高至 66.88%，AUROC 从 73.20% 升至 74.81%，但已知正确接收净损失 40/1248 条。11→16 类固定误收率增加 2.71 个百分点，16 次新增误收中有 14 次是未注册的 7-14 与已注册 20-12 混淆。额外加入等权证据的批次确认，在四阶段没有改变任何余量。下一步优先处理近邻身份冲突和误拒旧设备的代价。[逐包配对汇总](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r50/results/entry_events.csv)与[未知误收来源](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r50/results/entry_origins.csv)。

## r51 跨日统计与识别链路的约束

[第 51 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r51/report.md)从历史冻结协方差提取 16 个分支的跨日波动方向，额外传输 584590 字节，新增训练与地面样本读取均为零。软校正的末轮 AUROC 为 77.09%，与此前最佳 r47 等权控制的 77.13% 相差 0.04 个百分点。r49、r50、r51 复用 r47 等权的控制列在四个阶段各自 6912 次比较中均与原有分数逐项一致。只看已知接收 ≥90% 和已知正确损失 ≤2 个百分点所容许的最高拒识，软校正为 38.54%，原等权为 35.21%，两者都远低于 90%。

[模块定位](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r51/modules.md)表明，末轮恢复路关闭拒识认对 691/1248，错认的 557 条中有 475 条在正确组内依然排名落后。正确提名被拒 88 条。八分支原生与映射后同样的余弦排序，真实身份排第一分别为 47.52% 和 56.49%。跨日方向也含有较多身份差异，应保护稳定的设备区分信息。上述是当前单接收机开发任务的误差分解。

## r52 限制日期校正对登记设备间差异的影响

[第 52 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r52/report.md)对每个原生分支的日期算子作正交投影，使登记中心差异在线性变换时保持不变。恢复路跨日期设备间方差只损失 0.60%，但日期波动也只削弱 4.79%。单位化后两者均放大。相对原软校正，末轮净多接对 17 条已知、多误收 20 条未知。AUROC 为 77.14%，与原等权和原软校正的微小差异在逐台剔除时可变号。

[指定模板的配对诊断](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r52/results/claim_separation.csv)显示，在一个真实模板上比较本机与未知分数时，末轮平均胜率 93.20%。将对手换为同一未知包在全库的最高分时，胜率降至 57.67%。第一种诊断在评分时用到了真实设备身份，只用于分析模板竞争。下一步检验不同来源的证据能否独立确认同一身份。

## r53 神经特征与频率两组证据是否支持同一身份

[第 53 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r53/report.md)只拆分原 r47 的固定比较器，分别用 PAMF 与频偏、频谱提名。26 类同包首选一致的 140 条已知中有 91 条选对；43 条固定未知也会同选，其中 22 条被放行。软重合主版 AUROC 为 77.94%，比等权高 0.81 个百分点，逐台剔除未知设备后差值可变号。净少接对 11 条已知，多误收 11 条未知，联合成功 135/960。六类到 16 类的总体排序都低于等权。

[同台同日错配表](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r53/results/family_confirmation.csv)显示，已知在同包、跨包条件下的一致率为 11.22% 和 9.55%，固定未知为 8.96% 和 7.84%。频率分量单独选中真实设备仅 11.94%，硬互检 AUROC 只有 61.31%。应寻找跨日可重复、又能独立区分易混设备的验证信息。

## r54 八相位响应的高阶统计

[第 54 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r54/report.md)在原始与恢复两条路径复用同一次八相位前向，提取第一、二次谐波的功率和双谱核。原 55 块支持特征与 r47 逐值相同。附加耦合项单独在指定模板上胜率为 80.37%，让未知在全部模板取最大时降至 38.71%。固定未知相对登记参照的平均平滑秩达到 60.60%。跨日未知与同日其他注册设备有明显差异。

耦合版末轮 AUROC 75.01%，比等权低 2.12 个百分点，逐台剔除后仍下降。净多接对 23 条已知，也多误收 43 条未知，三次联合成功 126/960。比 r47 多存 4.16 MB 的本地登记特征。当前先保留此项作为负结果。[独立秩统计](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r54/results/harmonic_rank.csv)与[配对错误](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r54/results/claim_separation.csv)。

## R17B 联测至第 54 轮的复盘

R21 至 R54 共 34 轮，在相同 26 类、恢复路提名、相同跨日查询上有 272 个冻结分数列，含重复对照。按排序、实际工作点和约束下的经验上限分别看待。以下为事后对照，未选定新部署模型。

|诊断口径|对应列|结果|
|---|---|---:|
|已知与未知排序 AUROC|r53 overlap_event|77.94%|
|正确接收与未知拒识调和均值 H|r50 witness_event|53.07%|
|已知接收 ≥90% 且正确损失 ≤2 个百分点时的最高经验拒识|r51 day_event|38.54%|

62 列满足两项已知工作点约束，零列的 AUROC 达到双 90% 所需的 81%。高模板相似度对同包验证有用，但多候选取最大和跨日高分尾部是不同问题。新增证据需要同时检查对全库对手、正确提名子群和固定未知注册增量的改善。

## r55 模板风险和设备对误收

[第 55 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r55/report.md)用星上登记支持轮流模拟未知设备，估计各模板对异机高分的吸引力，按版本校正匹配证据。相比 r47 等权，主版末轮少误收 16 条、少接对 25 条，额外损失 2.0032 个百分点，比允许的数量多 1 条。初始类多接对 2 条，历史新增少接对 19 条，本批少接对 8 条。AUROC 77.30%，比等权高 0.17 个百分点但逐台剔除时可变号。三次固定未知误收净增均未超过 2 个百分点。

[登记风险与跨日误收](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r55/results/risk_transfer.csv)的末轮秩相关为 0.319，原等权误收量两个日期间的秩相关为 0.866。在两个日期均被误收的条件下，来自同一台未知设备的记录对有 40.09% 重复命中同一内部模板，不同未知设备的对应比例为 6.24%。[逐台剔除](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r55/results/recurrence.csv)后范围仍不重叠。下一步优先检查模板内局部易混区域，避免针对整台设备统一放宽或收紧。

## r56 同模板校正与模块归因

[第 56 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r56/report.md)检验其他设备上的匹配模式能否提示局部误收风险。26 类时，在原等权首选相同模板的 14378 对真实与异机记录上，模板分数 AUROC 从 79.75% 升至 81.12%。但对完整已知与未知，动态 AUROC 由 77.30% 降至 75.80%。相对 r55 少误收 29 条，少接对 41 条。两日校正量自身的排序分别为 48.98% 和 57.00%，证据不稳定。

[已知误差交集](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r56/results/overlap.csv)显示，恢复路同一批 1248 条已知，PAMF 原生八分支、映射后八分支、R17B 分别认对 593、705、691 条。R17B 的 557 条错误中有 440 条在三种排序下都错。只改新旧组选择至多修复 82 条，其余 475 条中 415 条来自新设备。映射总体净多认对 112 条。与映射后余弦排序相比，R17B 初始设备净多认对 22 条，新增设备净少 36 条。仅从这些交集无法分离骨干、跨日特征与五样本模板各自的贡献。

已知正确提名被拒 142 条，未知误收 167 条。只改 R17B 对外提名，独立拒识的判定保持。后续优先区分模板内分数、模板间竞争与历次准入的影响，继续保持登记和拒识接口独立。

[冻结决策分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r56/results/causes.csv)显示，末轮 167 条未知误收中有 157 条沿用上一阶段接收，136 条自首次注册起每版均通过。142 条误拒正确提名中，50 条全局分低，63 条受新模板胜出条件限制，29 条准入优势不足。前两批新增设备中 54 条因最后一批未胜出而无法恢复接收。后续应分别验证旧模板自主恢复接收和持续高分异机复核。

## r57 旧模板恢复和持续放行复核

[第 57 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r57/report.md)交叉开关旧模板恢复和已通过判定复核。相对 r55，复核让 10 台固定未知中四版一直误收的记录从 172 减至 159，末轮少误收 12 条、少放行 35 条已知错认，同时少接对 12 条。旧模板恢复在三次扩库均未触发。

[登记侧重放](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r57/results/limit_native.csv)发现，影响恢复门限的极高分伪未知在上一版全已通过。真正等待恢复的伪未知只有 2、10、18 条，最高分均低于相应上界。在[26 类实际联测](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r57/results/effects.csv)中，等待恢复的 45 条正确提名最高分为 5.67，低于 6.58。90 条固定未知最高分为 5.81。后续检验仅按实际恢复条件控制该项风险，登记样本稀少和已知未知重叠需同时报告。

## r58 按真实恢复条件重估上界

[第 58 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r58/report.md)只用此前被拒、本轮过全局门限且旧模板胜出的伪未知估计恢复门限。三个阶段分别只有 2、10、18 条符合条件。登记内误收为零，末轮实际等待的 73 条固定未知中却有 44 条通过。

[配对分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r58/results/effects.csv)表明，原联合版到条件恢复版，26 类多接对 35 条，其中 34 条来自前两批新增设备。多误收的 62 条未知中 44 条由本次恢复，18 条由此前恢复延续。另多放行 28 条已知错认。末轮未知拒识下降 12.92 个百分点，固定未知误收相对上次扩库净增 7.71 个百分点。预期的历史恢复出现，但未通过风险要求。

[实际等待集合的排序](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r58/results/waiting.csv)中，当前 35 条正确提名对 73 条固定未知的组合分数 AUROC 为 51.78%，只用赔率为 50.14%。应优先研究在这一子集仍有区分力的独立匹配信息。仅用当前分数重估门限无法可靠解决跨日误收。

## r59 冻结时域与功放分支的通道相关性

[第 59 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r59/report.md)用同一接收包 64 个时间位置上的通道相关性，核验旧模板的额外恢复申请。保持 r57 全局门限和原准入。末轮 35 条等待的正确提名对 73 条固定未知，原证据排序 AUROC 51.78%，时域 51.43%，功放 69.35%，跨分支 66.73%。两日功放证据为 80.13% 和 55.87%，逐台删除未知后两日合并仍在 67.10% 至 74.72% 之间。

[三项配对](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r59/results/witness.csv)相对 r57，跨分支主版多接对 26 条、同时多误收 21 条固定未知，超过 2 个百分点的预算。功放对照多接对 19 条、多误收 5 条，三次注册前后误收净增最大 0.42 个百分点。它在全部已知上独自选择正确模板仅 281/1248。匹配能力和对现有分数的互补价值需分开评价。额外恢复的核验仍未触及连续四版通过的 159 条固定未知。

## r60 持续放行与误认接收的区别

[第 60 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r60/report.md)把功放相关性从补充恢复延伸到首次与持续放行的检查。末轮在 159 条持续误收中拦下 3 条，均来自同一台固定未知，同时损失 4 条正确接收。比只检查当前阶段的方案多拒绝 1 条正确提名，未多拦下任何未知。

[已接收记录的排序诊断](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r60/results/active_ranks.csv)中，功放余量对正确提名和未知的 AUROC 为 77.38%，对错认提名和未知只有 56.79%。限制恢复路额外损失不超过 24 条正确提名时，单独沿该余量排序也最多再拦 42 条固定未知，拒识上限 69.38%。需要区分匹配当前最优模板的证据与属于整个已知集合的证据。单接收机开发仍未通过 P0。

## r61 功放整库非负重构

[第 61 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r61/report.md)按当前五条登记支持的功放相关中心重构单包，比较单模板、无约束整库、非负整库与额外重构收益。末轮恢复路的非负主版相对 r59 功放版少接对 14 条，多误收 7 条。已放行的错认已知对固定未知排序为 50.61%，原功放余量为 56.79%。

[移除真实设备模板](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r61/results/contribution.csv)后，597 条已通过的正确提名平均重构量下降 0.0840，361 条已通过错认仅降 0.0159。错认已知和误收未知平均各使用 15.83 和 15.84 台模板。登记留出时额外重构量在已知组更低，跨日方向却相反。后续重点分开设备特有的可重复信号和多设备共享的变化，保护对弱已知的辨别。

## r62 条件校正与身份边缘化

[第 62 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r62/report.md)在同一批登记记录中拟合已知同设备与异设备两种关系，估计给定已有分数后功放相似度还能增加的证据。恢复路 26 类条件求和主版比 r59 功放版拦下 17 条未知、新放行 5 条，净少接对 4 条，H 为 54.22%。条件首选消融 H 为 54.25%，正确接收 47.68%，未知拒识 62.92%。固定条件校正再对全部候选求和，四个阶段的整体 AUROC 均未超过只看首选。末轮主版新增证据对基准已放行的 361 条错认和 189 条固定未知的排序为 64.21%，上一轮非负整库为 50.61%。[分组与改判](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r62/results/mixture.csv)

## R17B 联测至第 62 轮的复盘

同一开发面板的 42 轮、336 列恢复路对照中，H 由此前最高 53.57% 升至 54.25%。逐台移除一个已知或固定未知设备后，条件首选对照相对此前最高的增益仍为 0.30 至 1.02 个百分点。两种条件版之间的 H 差异可变号。AUROC 最高 77.94%，已知双约束下拒识的事后上限最高 38.54%，均与第 54 轮复盘一致。按实际冻结工作点，70 列满足两项已知条件，其中最高未知拒识为 33.75%。未达到 P0。[26 类历史列](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r62/results/r17_archive.csv) · [配对剔除](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r62/results/h_deletion.csv)

## r63 方向、强度与候选范围

[第 63 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r63/report.md)将 r62 的原功放与条件功放证据按各自登记组内标准差归一化，再交换两种标准化强度。配对结果表明，末轮四组条件中改用较低的登记强度平均提高 AUROC 3.37 个百分点。固定条件方向和全部候选，较低强度比高强度多接对 12 条、少误收 44 条。固定较低强度后单独把原方向换成条件方向，首选和求和的 AUROC 分别提高 0.11 和 0.14 个百分点。

[八个工作点](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r63/results/factorial.csv)中，条件方向高强度求和的预登记主版未超过原条件求和，四阶段固定未知误收为 228、209、226、221。两轮印证权重变化会放大其他设备的补分。后续应分别检查登记估计稳定性和跨日迁移。[配对变化](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r63/results/paired_axes.csv) · [主效应与交互差](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r63/results/effects.csv)

## r64 三种通道相关性与设备留出

[第 64 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/report.md)在五折登记表中逐台排除设备的相关行列。26 类联合证据在 20 台留出设备上得到正贡献，单独功放为 14 台。但在另一日期的已接收错认和固定未知之间，联合新增分数的 AUROC 只有 43.58%，同强度的联合对照为 43.33%，原功放条件求和为 64.21%。登记日分离更好，跨日表现却下降。联合主版末轮少接对 4 条、多误收 32 条，未通过 P0。

评分侧[移除真实候选](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/results/attribution.csv)后，联合增量在已接收认对组的 AUROC 从 62.75% 降到 49.25%，错认组从 43.58% 变为 43.69%。[r62 同组对照](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/results/prior_attribution.csv)在错认组从 64.21% 变为 64.92%。其余模板保留了错认组的大部分排序信息。此诊断只改变增量分数的事后计算，后续需检验这些模板的响应在两日之间能否保持稳定。

### 26 类的识别与拒识瓶颈

第 56 轮和第 64 轮使用同一批 WiSig 记录、同一套 R17B 提名、同一登记顺序和每台 5 条支持。下表把[关闭拒识的身份分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r56/results/bottlenecks.csv)与[第 64 轮主版的逐台判定](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/results/devices.csv)按设备组对齐。DURA 路每台 48 条，表中数字均为条数。原生与映射是 PAMF 八分支对同一批支持中心的余弦排序对照，映射采用冻结的 C8 残差典型相关变换。两者都用于诊断，并非 R17B 内部逐层输出。

|设备组|条数|原生认对|映射认对|R17B 认对|仅分组错|组内错|正确却拒|正确接收|错认接收|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|初始 6 台|288|148|173|195|33|60|9|186|61|
|前两批新增 10 台|480|279|281|262|19|199|31|231|148|
|末批 10 台|480|166|251|234|30|216|62|172|154|
|合计|1248|593|705|691|82|475|102|589|363|

关闭拒识，每条已知落入认对、仅新旧分组错、给对分组仍错三类之一。最后一类占 475/557，其中 415 条来自新增设备。三种排序重叠的错误为 [440 条](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r56/results/overlap.csv)。原生到映射净增 112 条，说明支持中心与对应特征的几何关系对跨日排序有影响。R17B 相较映射对照在初始设备净增 22 条、在新增设备净少 36 条。这些差值同时涉及特征表示、少样本模板和排序规则，单独的 PAMF 主干或域适应损失仍待匹配消融。

保留当前提名，独立拒识每挽回一条误拒的正确提名，最多多一条正确接收。本轮 102 条此类误拒中，93 条来自新增设备。末批 234 条正确提名被拒 62 条，比例 26.50%，初始组为 9/195（4.62%）。即使全部放回，正确接收率上限为 55.37%。另一方面，固定拒识输入和状态，仅更换外部身份提名会保持已知接收率 76.28% 和未知拒识率 56.46%。这两项和正确接收率需要分别追踪。当前 480 条未知误收 209 条，双 90% 要求误收至多 48 条。全局平移本轮阈值并同时保住两个已知约束时，[事后最高拒识](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/results/metrics.csv)为 31.25%，仍需改进成员区分能力。

固定 R64 对每条查询的判定，[比较两日正确接收](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/results/module_days.csv)，原生八分支、C8 映射和 R17B 分别接对 504、593、589 条。与映射对照相比，R17B 初始组净多接对 20 条，新增组净少接对 24 条。新增组在两日分别少 7 条和 17 条。R17B 的 363 条错认接收中，298 条即使给出真实新旧分组也排错，283 条在三种排序下都错。两类有交集。三种排序共用同一拒识结果，未知拒识率相同。

## r65 移除首选模板后的功放响应

[第 65 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r65/report.md)把 r62 的条件求和分数拆成整组响应水平与模板对齐两部分。再同步移去首选模板、重新归一化剩余分数，检验其余模板的一致性。该增量在 r59 已接收错认和固定未知误收之间的 AUROC 从 6 类时的 35.51% 变为 26 类时的 66.01%，末轮两日为 65.22% 和 66.67%。主版把它加回原条件求和，末轮净少误收 7 条，同时少接对 9 条。全程未知误收 211、188、170、170，最后一次扩库仍有 15 条新误收和 15 条新拦截。三次注册前拒绝、注册后正确接收合计 171/960。

末轮恢复路 H 为 54.2686%，比此前 r62 条件首选高 0.0222 个百分点。[按登记组对设备配对重采样](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r65/results/paired_devices.csv)时，10000 次中仅 51.29% 更好，差值中间 95% 的范围为 −0.85 至 +1.09 个百分点。P0 未通过。

[单独置换功放响应](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r65/results/pa_parts.csv)后，原功放与模板的对应项在错认组有 63.29% 的 AUROC，公共水平为 50.54%。[限制在同一场景、单条替换](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r65/results/pa_single.csv)时，错认组的原包、同设备另一天、当日其他设备分别为 62.53%、60.84%、56.94%。认对组对应为 78.32%、71.00%、51.49%。跨包分析仅用于冻结后归因。后续需先分清设备本身和公共模板偏好各自贡献多少，再判断弱已知应如何利用次选信息。

## r66 解除匹配分重复影响与校正功放模板偏好

[第 66 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r66/report.md)将条件功放增量里的匹配回归项移回匹配侧，用功放响应单独归一化，再以登记支持估算其余模板天然受到的偏好。26 类末轮 r59 已接收错认与误收固定未知之间，次选增量 AUROC 从 66.01% 提到 68.36%，加入模板偏好校正后降回 63.17%。偏好估计本身能[迁移到两个后续日期](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r66/results/preference_shift.csv)，但扣除后在错认组的分离变差。

[逐包分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r66/results/penalty.csv)显示去掉回归项在两个向量中的重复影响，直接解除了仅依赖原匹配分的惩罚。末轮已接收认对、错认、误收固定未知三组由此平均增加 0.11362、0.10998 和 0.10992。主版相较 r65 挽回 9 条正确接收，多接收 15 条错认已知、19 条未知，无反方向改判。末轮 H 低 0.99 个百分点，逐台去掉一台仍低 0.62 至 1.27 个百分点。固定未知误收为 215、204、194、189。开发 P0 未通过。下一步需从登记支持估计位移并检验动态边界，保留从未见过的设备和新录入设备两侧的风险。

## r67 登记位移与排序下界

[第 67 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r67/report.md)从五折登记记录删去自身模板，估计原次选判定中由重复使用匹配分引入的位移。末轮主版估计 0.10521，固定未知的实际平均为 0.08979。相较 r66 的功放单独归一，少误收 18 条、少接对 13 条。每个阶段的已知与未知顺序逐对保持不变。逐包解析对照相较 r65 只多拦下一条未知，其余判定不变。主版连续三批先拒后正确接收 174/960，固定未知误收 206、182、165、172。

[冻结分数的排序下界](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r67/results/rank_obligations.csv)显示，26 类恢复路若要求拒绝 90% 未知，主版排序最多接收 584/1248 条已知，其中正确接收上界为 388/1248。P0 需要至少接收 1124 条并保住 667 条正确提名。即使保持当前身份分类器，若要达到联合约束，至少有 540 条已知涉及需要改变的排序，涉及 55636 对已知与未知。逐包解析对照的下界仍有 54770 对。改进应优先寻找单包身份可分性的新证据，继续单独追踪接受边界。

## r68 删除一条支持记录能否识别误收

[第 68 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/report.md)保持参考设备和冻结校准不动，对每个候选分别删除它自己的五条支持之一。在恢复路 26 类下，r65 误收的 170 条固定未知中，45 条至少一次改变内部首选设备，只有 11 条至少一次转为拒绝，两者只重合 1 条。相比之下，584 条原来认对并接受的已知有 45 条至少一次转拒。这项诊断只更新当前匹配分，保留功放分支、过去边界和原身份提名。[逐日删样重放](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/results/influence.csv)

[在相近首选分数和分差内比较](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/results/influence_matched.csv)，按候选稳定性校正的主版增量对错认已知与误收固定未知的排序为 62.89%，对认对已知与误收固定未知只有 40.33%。[进一步只看同首选模板的配对](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/results/influence_template.csv)，错认组胜率降至 51.19%，认对组降至 30.30%。原先对错认组的部分区分来自模板间差异。末轮净少误收 3 条、少接对 21 条，AUROC 降低 0.79 个百分点，正确损失达到 10.26 个百分点。新主版未通过 P0。后续需分离设备自身的正常波动与某条查询特有的支持依赖，避免直接把不稳当成未知证据。

## r69 多个设备共同支持与模拟未知偏差

[第 69 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r69/report.md)从每个注册前缀的支持响应估计模板对概率，扣去对角项及单模板效应。r65 原来误收的 170 条固定未知中，去掉最高两个候选后仍有 95 条能通过全局匹配门限。原来已放行的 344 条错认已知中也有 301 条通过。纯配对版在恢复路末轮接回 18 条正确提名，同时增加 19 条错认接收和 24 条未知误收，H 降低 0.96 个百分点，P0 未通过。

[逐列隐藏的同掩码比较](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r69/results/pair_by_omission.csv)固定相同的可见候选和已知样本。26 类下，纯配对分量区分已知与隐藏自身模板的模拟未知，平均 AUROC 为 63.99%，改与全程未注册的 10 台比较后为 48.84%。26 种遮挡位置中有 21 个方向一致。仅删除最终候选列仍保留该设备在登记统计中的贡献。下一轮应量化先排除设备再统计的影响，避免误把遮挡敏感性当成真实拒识能力。

### 模拟未知的构造会影响结论

[第 69 轮补充归因](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r69/results/pair_role.csv)保持每次评分可见的模板完全一致，只改变隐藏设备是否参与登记配对统计。26 类时，去掉它的探针行后，模拟未知的平均 AUROC 降低 12.22 个百分点，真实未知仅变动 +0.08 个百分点。26 台中有 24 台模拟表现下降。进一步同时去掉探针和候选后，模拟与真实未知的平均有向差由 +15.15 降到 +1.54 个百分点，但每台差距绝对值的均值仍为 15.46 个百分点。

后续留设备验证要明确排除发生在哪一层，区别只隐藏末端分数、排除登记配对统计和全流程留出设备。建模时优先从可独立构造的统计环节之前排除留出设备，复核单台差、绝对差与两日变化。当前结果仅针对固定的配对响应表，前端和原参考坐标仍共享。

## R88 与 R67 全 clean 配对

[联测报告](../automation_reports/CV-SincNet/20261227-phase2-osr-clean-r88-wisig-s2026092701-r01/report.md)与[四阶段交互表](../automation_reports/CV-SincNet/20261227-phase2-osr-clean-r88-wisig-s2026092701-r01/compare.html)固定原来的 130 条支持和 1728 条查询。R88 用 S0Q0 和 neighbor，R67 用 exact_offset 及原接收、DURA 两路。保持 practical 时，改用 R88 后 26 台的正确接收率从同输入 R17B 的 38.78% 升至 53.04%，独立拒识判定完全一致。两侧均用 R88 后，全 clean 相对 practical 的开集 H 提升 12.33 个百分点，正确接收率提升 10.90 个百分点，未知拒识率提升 14.17 个百分点。

**经验与失败。** 全 clean 末轮闭集正确率 85.18%，正确接收仅为 63.94%。265 条正确身份被拒，4-1、20-12、4-10 三台占 105 条。4-1 在 16 台时首次注册，R88 判对 44/48，实际接对 2/48。注册前能拒绝和注册后能接收应按同台分别评价。两侧末轮 AUROC 都低于双 90% 的必要下界 81%。后续回到 practical，通过星上支持估计同一设备的正常波动，跟踪每次注册的新类正确损失和固定未知风险。全 clean 保留为诊断对照。

### R88 正确提名仍需更强的拒识排序

在两侧预测冻结后，按 R88 身份是否正确将已知组分解，保留各组在原设备宏平均中的相对权重。记 B 为闭集正确率。在固定点允许的正确接收损失仅为 0.02，原本判对的记录至少需接收 1−0.02/B。若同时拒绝至少 90% 的未知设备记录，则正确提名已知对未知的条件 AUROC 至少为 0.9(1−0.02/B)。这是必要条件。下表由同一批预测和分数直接计算，没有回写门限。

|已注册|practical 条件 AUROC|必要下界|clean 条件 AUROC|必要下界|
|---:|---:|---:|---:|---:|
|6|88.18%|87.93%|94.75%|88.17%|
|11|79.29%|87.52%|94.46%|87.93%|
|16|79.26%|87.47%|88.83%|87.96%|
|26|81.60%|87.21%|82.45%|87.89%|

26 台时，已知错认组对未知的 AUROC 在 practical 为 69.48%，在 clean 为 40.99%。用 B 与 1−B 对两组 AUROC 加权可准确复原总体 AUROC。两侧正确提名组均未达到必要下界。4-1 的全部 48 条 clean 查询单独与 480 条未知比较，AUROC 仅为 21.48%。下一步应检查新设备支持的预测范围与强模板误吸收，防止用全局阈值移动掩盖设备间差异。

## r70 固定 R88 后的预测比校准

[本轮结果](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r70/report.md)与[交互对照](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r70/compare.html)固定 R88 S0Q0 身份。practical 侧的拒识器从每轮登记支持估计组内和组间方差，再按设备后验预测分布计算相对背景的似然。校准统计前先排除模拟未知设备。直接复用已经冻结的 R88 身份与目标侧盲特征，后续仅替换独立拒识方法。

**早期优势没有延续到末轮。** 相较同输入下 R67 exact_offset，6、11、16 台时未知误收净减少 33、36、26 条，正确接收净变化为 0、−1、+1 条。26 台时未知误收反增 4 条、正确接收减少 8 条，H 降至 57.61%。与只遮挡末端候选相比，估计前排除模拟未知只改变末轮四条接收判定。下一步要检验不同设备的波动差异和新增设备的误拒风险，并固定全程未知组，区分库规模变化与未知设备组成变化。R67 继续作为末轮比较基准。

## r71 设备方差和跨视图共同身份

[四组配对结果](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r71/report.md)与[固定设备表](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r71/results/fixed_panel.csv)表明，11 台时按设备收缩、要求同一身份的主版比 R67 少误收 18 条全程未知，多接对 3 条。16 台时总体未知拒识上升，固定未知却多误收 10 条。末轮 H 降至 56.49%，相对 R67 少接对 34 条，其中末批占 28 条。

固定最初 6 台与 10 台全程未知比较，四轮 AUROC 为 86.74%、87.61%、84.88%、85.67%。同一末轮的新增 10 台对这组未知只有 69.15%。[方差分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r71/results/variance.csv)显示，五条登记支持的离散对后续实际距离仅有弱相关，按设备估计离散不足以处理跨日偏移。后续同时报告恒定组与新增组，避免把设备组成变化误读为边界更新收益。

## r72 子带覆盖与注册增量

[本轮结果](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r72/report.md)用原始、DURA 及双路局部频域投影检验已知设备均值子空间对单包的解释力。R67 重新前向的四轮分数与原值完全相同。双路修正末轮 H 56.63%，少接对 16 条、多误收 11 条。校准期模拟未知上的子带 AUROC 为 65.70%，实际未知上为 53.64%。

[同包前后差分](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r72/results/span_gains.csv)显示，末批新增和全程未知的双路子带 AUROC 从注册后绝对量的 47.08% 提升到增量的 66.91%。但 11→16 台时从 62.62% 降至 54.72%。下一步检验在同一中心和度量下仅计算新设备的条件覆盖增长，区别观测本身容易被解释与新增设备确实提供新证据。

## r73 条件覆盖增量与负修正加权

[本轮报告](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r73/report.md)将设备子带增量分为直接前后差和固定同一度量的新中心条件增益。在 16 台时相对 R67 少误收 32 条，多接对 1 条，H 提升 1.71 个百分点。到末轮，固定未知误收从 169 条降为 158 条，正确接收同时减少 17 条。H 增量只有 +0.052 个百分点，[配对重采样](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r73/results/paired_bootstrap.csv)的 95% 区间跨零，保留 R67 基准。

[逐对符号分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r73/results/growth_order.csv)发现，末批对全程未知的条件增量 AUROC 在乘以本批身份权重前为 64.03%，之后为 52.61%。双方均为负修正的配对贡献 −11.50 个百分点。更高的本批权重会放大本批已知样本的负修正。下一轮需检验去除乘法以及分别对两项证据保持单调的组合，并保留首次注册的独立检查。

## r74 按修正符号加权的效果和代价

[本轮结果](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r74/report.md)保持与 R73 相同的全部登记支持、盲证据和 R88 提名，将负修正的权重由 p 换成 1−p。[符号归因](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r74/results/sign.csv)显示，新增设备对全程未知的修正项 AUROC 从 52.61% 提高到 70.45%，旧设备则从 57.17% 降到 36.20%。末轮比 R73 新增设备多接对 3 条、历史设备少接对 28 条。相对 R67，未知拒识提高 6.25 个百分点，已知正确接收降低 3.37 个百分点，H 增量的 95% 区间仍跨零。

末轮 139 条未知误收中有 122 条此前已被误收。只控制本次新开边界，仍会保留超过 90% 拒识目标允许上限的错误。后续对旧库可解释的设备、新增设备与全程未知分别建模，以减少无关注册对旧库的影响并复核持续误收。保持 R67 为正确接收对照，R74 为高拒识率对照。证据重放已在冻结同输入下验证，末轮批量评分约 0.085 秒，在线单包仍须实际双路前向。

## r75 旧库、新批次和未知背景

[双组同时留出的实测](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r75/report.md)保持 R88 提名及同一库的原始与 DURA 子带响应。相对 R74，26 台时历史多接对 22 条，本批少接对 20 条。全程未知中四轮一直误收的从 104 减少到 101 条，连续两轮误收却从 122 增至 138 条，本轮新误收从 17 增至 37 条，末轮未知拒识下降 7.50 个百分点。

[分量诊断](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r75/results/role_evidence.csv)显示，末批对固定未知，新增组对数似然比单独排序 AUROC 77.47%，加上权重且旧组中性为 48.98%，同时使用两种似然为 45.81%。需要将组别证据和成员证据区分开，避免把旧组的模糊解释当作接受许可。后续保留分数变化、历史正确数、[连续与反复误收](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r75/results/roles.csv)三种证据。

## r76 条件峰值与一致误收

[本轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r76/report.md)对每台设备的响应控制其余模板，再分别比较双核各自取峰与共同身份取峰。相对 R67 前三轮 H 增加 3.69、4.87、3.97 个百分点，末轮下降 0.01 个百分点。首次 698 条未知误收中，658 条两核指向同一设备，617 条连 R88 也一致。[按模板分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r76/results/template_hubs.csv)显示，6-15 与 14-10 合计占同峰误收的 93.47%，两日均集中。26 台时部分模板主要吸引单一未知设备。要验证仅用登记支持能否估计这种集中风险，进一步区分同模板内部的真匹配与背景相似。保留固定未知四轮交集与最后两轮交集。

## r77 模板响应与 R88 单调组合的下界

[模板级密度实验](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r77/report.md)的共享均值对照末轮拒识 83.125%，但正确接收降至 41.19%。分模板主版拒识 77.50%，正确接收 43.75%。固定未知误收 108 条，四轮均误收 72 条。登记模拟与真实同峰误收的模板间秩相关在首批为 −0.203，末轮为 0.341，未获得可跨阶段稳定复现的风险顺序。

[等误收分析](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r77/results/matched_counts.csv)显示末轮相同 48 条误收下，R76 最多保留 442 条正确提名，目标至少需 782 条。[单调组合下界](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r77/results/dominance.csv)把 R67 和 R70 至 R77 的 72 列裕量一起比较。满足已知接收和正确损失要求的全局单调判定，末轮至少误收 240 条，即使按 R88 提名分组仍至少误收 110 条。该结果限于本面板和这组分数。后续优先增加能改变同模板内部排序的观测，避免重复对这批最终分数进行单调重组合。

## r78 跨字段投影、同峰分歧与边界幅度

[同频点的三时段投影](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r78/report.md)在共用复增益模型下保持不变。末轮比 R67 多接对 2 条，同时多误收 25 条未知，H 降至 56.21%。[符号分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r78/results/saturation.csv)表明首批原双核一致误收中的 382 条与新投影首选不一致，其中 140 条仍获正修正、165 条即使获负修正也有至少一个单位的原始裕量，最终仍放行 371 条。末轮 73 条分歧中还有 47 条被加分。

[80 列单调组合](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r78/results/dominance.csv)在末轮解除了 3041 对冲突，所证误收下界只从 240 降至 239，按 R88 提名分组后仍有 103 条，目标最多 48 条。后续优先识别头部强分歧及同模板内的异机证据，同时保护强真匹配。

## r79 首选分歧的符号和修正幅度

[报告](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r79/report.md) · [分歧归因](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r79/results/profile.csv) · [交互比较](OSR_R88_DEVELOPMENT.html)

R88 固定，R79 用两路独立首选总分与共同身份最优总分的差，只对无共同峰的单包减分。6、11、16、26 台的 H 为 62.63%、59.64%、60.46%、57.44%。末轮全程未知误收从 R67 的 169 条降到 97 条，正确接收从 662 条降到 560 条。取消限幅仅额外纠回 7 条并多拒 10 条正确身份，31 条原分数至少为 1 的未知误收全部保留。

**经验。** 首选分歧能指出一批未知误收，末轮 806 条提名正确的查询也有 482 条存在分歧。固定误收 48 条的排序诊断中，R76 可保留 442 条，R79 仅 411 至 414 条，目标为至少 782 条。已有 88 列分数做全局逐坐标单调组合，在已知接收和正确损失均达标时至少误收 231 条。后续把重点转向稳定的身份验证特征，保护跨日仍然正确的身份。保留 R67 与 R76 两个对照，未晋级。

## r80 时间关系与跨日重复误认

[报告](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r80/report.md) · [跨日分解](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r80/results/cross_day.csv) · [同输入交互比较](OSR_R88_DEVELOPMENT.html)

固定 R88 后，用两个 PAMF 分支各自的 64 个时间位置间关系做身份验证。末轮从 R67 的 662 条正确接收增到 713 条，未知误收从 169 条增到 247 条。两路在同一未知记录上首选相同的比例为 35.00%。排除同日后，同一未知设备两条记录上两路相同首选为 21.42%，不同未知设备只有 3.59%。跨日相似误认仍然存在。R76 两核同峰且已放行的末轮 98 条未知，R80 全部误收。

**经验。** 继续比较单包对特定模板的绝对支持强度。用实际未知误收数相同的排序指标核对是否改善分离，再比较冻结点已知保持、全程未知变化与先拒后接对。跨日配对只作真值侧分析。开发单接收机结果未过 P0。

## r81 角度绝对强度与宽模板偏差

[报告](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r81/report.md) · [单设备偏好](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r81/results/attraction.csv)

查询相对五条本机支持的两两夹角，在可交换时均值为 60°。26 台时真设备的平均角为 56.59°，未知在全库的最大角均值却达到 63.49°。两路角度首选把 363/480 条未知指向 11-7。只用其他注册设备估计各模板的异机均角，与实际未知均角在 26 台之间的相关达到 0.9987。末轮 H 为 58.21%，净少误收 5 条也少接对 11 条。下一步分开估计模板普遍偏高与查询共性偏移。

## r82 消除模板偏好与实际误收转移

[报告](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r82/report.md) · [改判与首选变化](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r82/results/centering.csv)

只用注册支持估计模板偏移，再扣除当前单包的全库共同偏移。末轮已知的独立角度首选正确率 30.05%→51.68%。未知首选从集中于 1.71 台有效模板分散到 12.95 台。原有 363 条指向 11-7 的记录转走 343 条，其中仍有 91 条获准接收。H 相对 R67 在前三轮提高 5.18、4.39、3.20 个百分点，末轮下降 2.04 个百分点。固定未知最后一次多误收 11 条，未过 2 个百分点上限。下一步测量每个模板本机相对异机的正常增量。

## r83 角度响应匹配与同提名误收

[报告](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r83/report.md) · [同名配对](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r83/results/claimed_pairs.csv) · [单调判定下界](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r83/results/dominance.csv)

完整响应在 26 台时 H 为 56.23%，全程未知 11-20 的 48 条全部放行。对 R88 同一提名的正确设备，全部未知共有 15267 对可比记录。11-20→8-3 的 R83 分数使已知仅胜 19.5%，同提名的频带偏相关却有 64.9%。7-14→20-12 的 12 项证据合并日期后全低于 50%。单包同时核验同一候选可能保留部分原始信息，但仍需找出能区分高度相似设备的新证据。已有 120 列做逐坐标单调组合，即使各 R88 提名分别设规则，满足已知两项要求时也至少误收 90 条，远超 48 条。

## r84 候选绑定与共同误收

[报告](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r84/report.md) · [同一提名配对](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r84/results/claimed_pairs.csv) · [交互表](OSR_R88_DEVELOPMENT.html)

固定 R76 校准，改按内部身份选择或加权各模板验证增量。末轮主版未知拒识 76.04%，正确接收 46.63%，正确损失 17.95 个百分点。相对 R76 额外拦回 35 条未知，代价为 50 条正确提名。固定误收 48 条时，R76 保留 442 条，主版保留 425 至 426 条。两核、内部模板和 R88 同时指向同一身份的 75 条原误收中仍放行 60 条。长期问题是不同设备会稳定指向同一模板，需要独立验证证据。

## r85 时间位置与通道同时保留

[报告](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r85/report.md) · [跨日分段配对](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r85/results/claimed_pairs.csv)

重复段与后段的同机核在 26 台时独立首选正确率 42.95%，高于两段各自的 35.82% 和 39.18%，低于 R76 的 60.42%。固定误收 48 条保留 425 条正确提名，R76 为 442 条。7-14→20-12 的后段仅 50.6% 同名胜率，分日 49.0% 与 51.9%。单独保留位置仍然缺少稳定区分，下一步检验八个相位响应中被平均消去的分量。

## r86 用同一位置的接收 IQ 作相位参考

[报告](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r86/report.md) · [幅度与复响应](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r86/results/patches.csv) · [同一提名分析](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r86/results/claimed_pairs.csv)

C8 隐藏激活的一阶复系数与局部 IQ 共轭相乘。26 台时幅度对照 H 58.53%，复响应 57.97%，联合主版 58.04%。在 7-14→20-12 上，后者的独立证据在两个日期分别为 53.7% 和 30.9%。11-20→8-3 的幅度证据两日都超过 50%，但固定联合分数仅 20.3%。同一提名下的原始强度与最终排序还需分层检验，当前没有稳定的跨日相位增益。

[同名证据下界](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r86/results/conditional.csv)在允许各 R88 提名单独判定的条件下，末轮只用 144 列最终分数至少误收 88 条。增加提名处十个原始分量后，下界为 11 条。这个变化反映信息的互补性，实际判定尚未接近该下界。仅十个分量本身在 11、16 台阶段仍不足以靠单调组合达到目标。
