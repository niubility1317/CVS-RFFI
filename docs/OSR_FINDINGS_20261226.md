# 开放注册中的身份验证和动态边界

本阶段定位 **26 类下“已知但提名错误”与“未注册”的混淆**，并检验在同条查询上限制注册后新增误收的办法。当前 [独立拒识器](OSR_STANDALONE_20261226.md) 在没有身份提名时完成判定。域适应与注册使用 SCALR R17B，历史 R42 与 R20 结果单列。结论来自已曝光的单接收机开发面板。P0 仍未通过。

[交互总表](OSR_DEVELOPMENT_20261226.html) 按原始受扰、双路 DURA、日期、信道和注册阶段查看。各行的 B、C、A、R、H、AUROC 和 OSCR 使用同一模型和同一工作点。表中正确接收是全体已知里既接受又认对的比例。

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

## 四十四轮结论及可复用结果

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

[核正配对表](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r17/results/pairs.corrected.csv) 的 24 个跨轮新增误收数已按冻结预测[独立重计](../20261226-phase2-osr-pair-recount-wisig-s2026092701-r01/report.md)，其余 112 行及总体指标保持。首批注册令固定未知误收净增加 84 条，后两批合计纠回净 24 条。仍需解决两种视图共同误收的设备及首批注册后的大幅扩张。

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
