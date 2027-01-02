# PAMF 开集改造从原版 E50 继续

2026-12-29 用户明确修正研究起点，先给出原版的地面代理开集和原目标域正式测试结果，后续直接在原版基础上优化、续训和强化训练。停止四类从零训练路线。

## 2027 年 1 月 2 日用户补充联合 H 目标

**地面模型继续优化，最终接入冻结 PAGR 和 OSR 后，开集 H 需超过 80%。** 按既有定义，A 是在全部已注册查询中正确提名并放行的比例，R 是未注册查询中拒绝的比例。H = 2AR/(A+R)，两者都为 0 时记 0。按未舍入数值判断。已知接收率 C 包含错名，另外列出。

- 以原 6 台已注册、另外 30 台实测 WiSig 发射机未注册的首期为原需求。报告 6、8、11、16 和 26 台每期 H，五期等权均值、最低期和末期单列。从第一期到最后一期是否都超过 80% 另列，明确每个口径。
- 若首期已知识别保持 E50 的 226/288，至少要拒对 1175/1440 才能达到要求，比原版的 899 多 276 条。这个整数边界只用于解释指标，判定过程不使用已知及未知分母、类别比例或查询分位。
- 继续从同一完整 E50 学生续训到 E75。虚拟身份、训练、地面校准和地面候选选择依次限定为源 L、原可用的隐藏真值 U 及只评价的单一 V，不把真实未登记发射机补进源域训练，不用目标性能更新超参数、重排方案或移动阈值。默认头与编码器联合更新。
- 首轮前已登记的 R162、R172、R184、R196 保持预算和原方案，最终逐项补报 H。新研究优先考察直接优化 A 和 R 的调和平均、实测与虚拟换库以及三视图分支的训练效果。地面代理和真实联测分表。最终部署默认不根据开发面板的事后排名更改。

## 2027 年 1 月 2 日边界强化与虚拟身份

从同一原始 E50 联合续训到 E75 的 32 个版本已完成，均保留原六类头、数据角色和七景测试。用真实 30 台 WiSig 未注册发射机联测时，双模型方案相对 pOwn54 减少 87 条误收、增加 2 条已知接对，原闭集七景沿用 pOwn54 成绩。单模型 fieldFlip16 的真实拒识率为 61.94%，比 pOwn54 多拒对 64 条，代价是多误拒 9 条已知、少接对 4 条。五期完整目标尚未达到，保留原 E50。见[优先问题与四批记录](../PAMF_OPEN_PRIORITIES_20261231.md)和[最终五期报告](https://github.com/niubility1317/CVS-RFFI/blob/db04f9c153f2166f4bfcfa581716009d9e184a06/docs/pamf_boundary_20270102/README.md)。

## 2027 年 1 月 1 日的真实未知联测

**继续保留原 PAMF E50。** 本轮的主要未知组为六台注册身份之外的 30 台真实 WiSig 发射机，合计 1440 条固定接收记录。原版 E50 拒对 899 条，已知接对 226/288。配对的实测边界历史对照 brepel 拒对 914 条，接对 227 条，拒识率差的 95% 区间跨零。所有 19 种读出均未达到完整分组要求。结论与原始报告见[优先问题](../PAMF_OPEN_PRIORITIES_20261231.md)和[真实联测总表](https://github.com/niubility1317/CVS-RFFI/blob/1ef6bfeea23d161dd679423c1ee33ad37743a5f5/docs/PAMF_REAL_RESULTS_20270101.md)。

新增五批共 40 次首种子续训，从同一原三视图 E50 学生独立分叉。每行增加 25 轮和 5550 次更新，默认六类头与骨干共同训练，冻结后对每景 168000 条样本直接分类，再独立读取真值评分。累计 47040000 条次仅是模型与场景的重复曝光。40 份新权重均做了原七景，19 种真实联测读出对应 12 份权重，包括原版、源端确定的研究版本和历史机制对照。

- [R71 解析与实测构造](../../automation_reports/CV-SincNet/20261231-phase1-pamf-empirical-identity-wisig-m8-r71/report.md)、[R75 配对与构造](../../automation_reports/CV-SincNet/20261231-phase1-pamf-virtual-nearest-wisig-m8-r75/report.md) 和 [R77 原生拒识](../../automation_reports/CV-SincNet/20270101-phase1-pamf-native-rejection-wisig-m8-r77/report.md)。
- [R90 注册参考条件](../../automation_reports/CV-SincNet/20270101-phase1-pamf-registered-channels-wisig-m8-r90/report.md)、[R95 实测间隔与方向](../../automation_reports/CV-SincNet/20270101-phase1-pamf-parent-geometry-wisig-m8-r95/report.md)。[R91](../../automation_reports/CV-SincNet/20270101-phase1-pamf-channel-roster-wisig-m10-r91/report.md) 与 [R96](../../automation_reports/CV-SincNet/20270101-phase1-pamf-geometry-roster-wisig-m10-r96/report.md) 选定的 sOnly、axis162 均只作工程诊断。
- [R100 四份同预算对照](../../automation_reports/CV-SincNet/20270101-phase1-pamf-control-readers-wisig-m2-r100/report.md)和 [R105 不同接收机和参考条数](../../automation_reports/CV-SincNet/20270101-phase1-pamf-receiver-gallery-wisig-m12-r105/report.md)。R105 三个固定参照中仅一个达到追加实验条件，未新增该专项续训。

## 12 月 31 日的阶段结论

**Phase1 的源端首选为 pOwn54，当前完整系统保留原 PAMF E50。** pOwn54 的三种子原目标 clean 从 86.92% 升至 87.49%，星地六景均值从 70.58% 升至 71.14%。固定原地面映射与聚合系数的下游开发联测中，原 PAMF、pOwn54 原生、pOwn54 专用读出的五期平均 H 依次为 69.81%、68.80%、68.33%。原版默认定义保持。

12 月 30 日恢复研究后，共完成 92 次 E50 至 E75 的独立续训，含匹配对照和追加种子。每次新增 5550 步，保留原骨干与六类默认分类头联合训练。每行七景各 168000 条，累计 108192000 条次，重复种子和场景共用物理样本。

- [R63 三种子](../../automation_reports/CV-SincNet/20261231-phase1-pamf-protected-repeats-wisig-m12-r63/report.md)按已登记的源侧规则排序。[R66 复验](../../automation_reports/CV-SincNet/20261231-phase1-pamf-fresh-protected-wisig-m3-r66/report.md)中，四个保护版通过 WiSig 条件的三种新任务。独立模拟器同族换库仍只有 2.79%（pOwn54）。[R65](../../automation_reports/CV-SincNet/20261231-phase1-pamf-analytic-membership-wisig-m8-r65/report.md)新增八版均未达扩种子要求。以上任务与早期 R47 的指标分别保留。
- [R69 冻结推理接口](../PAMF_FROZEN_READERS_20261231.md)用于 OSR 组的真实未注册设备联测，限单种子与单接收机的开发面板。[R70](../../automation_reports/CV-SincNet/20261231-phase1-pamf-pgt2-membership-diagnostic-wisig-m3-r70/report.md)另在 Phase1 原窗口隔离核对历史 PGT2。两项仅作诊断，未回流训练或源端排序。
- [Phase1 交互对照](../PAMF_OPEN_TRANSFER_20261231.html) · [真实注册转移和误拒分解](../PAMF_OPEN_REGISTRATION_20261231.html) · [P0 至 P2 问题与证据](../PAMF_OPEN_PRIORITIES_20261231.md)

以下保留早期基线和按当时进度记录的试验过程。

## 固定的原始基线

使用 [当前定义](../PAMF_METHOD_DEFINITION_20261027.md) 和 [机器可读配置](../../configs/pamf_current_method.json) 指定的 Main split、三视图 Tri-SIG-TIME SSL、六类默认联合头、160 维身份向量，固定时间排列 [0,5,3,6,2,1,4,7]。父版本为 [原始发布](../../automation_reports/CV-SincNet/20261027-phase1-pamf-repl-shuffled-views-m16-r02/results_analysis.md) 的 E50 最终学生，20+10+20，共 11100 步，原执行提交 3ff8f4b7e85b5608f5b45350aa18081499a7ef1d。N607 原始物理路径如下，每个种子严格配对。

```text
/home/szu2070436088/2510044040/CV-SincNet/runs/20261027-phase1-pamf-repl-shuffled-views-m16-r02/F/main_split-repl-shuffled_time-3view-s<seed>/source/final_ssdg.pth
```

[8 种子基线页](../PAMF_ORIGINAL_E50_20261229.html)和 [R28 核验报告](../../automation_reports/CV-SincNet/20261229-phase1-pamf-original-e50-wisig-m8-r28/report.md)使用原生路径。01 至 08 的种子为 2026092701 至 2026092708。固定首种子作为早期研发的配对参照，按原始顺序，禁止根据目标测试表现选择父模型。R01 至 R03 的新增支路和 R04 至 R27 的四类训练全数保留作历史研究，不作为本线父模型，不与六类开集指标拼表比较。R28 是零更新核对。

## 后续实验

- 各候选从同折原版 E50 学生出发，保持六类原头和骨干联合训练。明确优化器、学习率、额外步数及是否恢复原优化轨迹，配相同预算的原配方续训对照。同一批发布多个可区分的版本。原模型和历史分数保持只读。
- 依据 [项目协议](../PROJECT_PROTOCOL.md) 第 4 节严格复用 F0 原始物理分组。L_s 6300，U_s 56700 且 TX 隐藏，V 27000。原完整 SSL 配方按 [定义](../../configs/pamf_ssl_trisigtime.json) 使用。任何经过明确登记的变更作为单独版本，保留原始对照。不从 U 的真实身份构造代理。只在合法地面源域选择和冻结版本。
- 源 V 对照用与 R28 相同的 15 对临时遮蔽、120 个跨接收机跨日方向、每个中心五条记录及原始七景。S、AUROC、OSCR、双机区分、CCR@10%、已知正确损失与最弱设备分列。六台均在父模型训练时可见，要区分代理未知与真实未知。
- 按原始目标测试契约逐版冻结并完成原目标域七景直接识别，每景 126000 条跨接收机和 42000 条跨接收机且跨日，按原物理 ID 和原评测窗口汇总 168000 条准确率及 Macro-F1。预测与真值独立，模型、阈值、对照及测试矩阵均在目标访问前固定。保留全部配对变化。目标结果仅用于独立报告，不进入下一轮参数、选模或阈值。地面源域通过后再与负责 OSR 的对话协调最终联测，保留原版对照。
- 使用 N607 所有显存满足要求的卡并按共享调度执行，保护其他任务。实测进度后估算并休眠，等待训练、测试及评分完成再作同组分析。

## E50 续训和 PAGR 诊断

[逐种子与逐景交互表](../PAMF_E50_OPEN_COMPARISON_20261229.html)把地面开集代理、原目标域闭集及模拟新设备分开列出。版本仅按预设条件判断，未向 OSR 交付新识别器。

- R29 未进入原版训练钩子，R30 遇到训练库的特征接口差异。两批均因技术错误停止，保留记录，没有用于后续初始化或成绩。R31 恢复原训练器，核实首步及完整 REPL 曝光。
- [R31](../../automation_reports/CV-SincNet/20261229-phase1-pamf-e50-open-extension-wisig-m6-r31/report.md) 和 [R32](../../automation_reports/CV-SincNet/20261229-phase1-pamf-e50-open-retention-wisig-m6-r32/report.md) 分别完成 6 个版本。E50 三视图、原联合六类头及完整学生参数以原分段方式微调到 E53，重置 AdamW。固定 666 步，逐轮学习率 0.000020、0.0000105、0.000001。跨接收机和日期的同机拉近提升地面 S，强约束加重已知错拒。两批均未通过全部地面条件。两批只在原六类上加约束。
- [R33](../../automation_reports/CV-SincNet/20261229-phase1-pamf-pgt2-paired-wisig-m3-r33/report.md) 固定原版 E50 前三种子。PGT2 接入后六景 S 均值 51.82% 至 79.74%，原阈值下 79.75%，OSCR 70.24% 至 89.93%。目标同种子原发布配对的六景准确率 70.58% 至 78.60%。沿用原观察窗，仅为已曝光恢复器的描述性诊断，不参与训练、选版和新泛化主张。
- [R34](../../automation_reports/CV-SincNet/20261229-phase1-pamf-e50-virtual-open-wisig-m7-r34/report.md) 七版中五版加入虚拟设备。从理想前导生成 18 对近邻，6 台五样本支持，6 台同族库外，训练时交换角色。冻结后用新种子的 18 对模拟设备检验迁移。vblend 的六景 S 从 45.34% 降到 25.16%，独立模拟成员 AUROC 49.40%，OSCR 18.50%，低于打乱配对的 18.80%。合成任务的六选一改善没有带来可靠的库外判别。
- weakpull 只对真实 As 添加 0.00625 倍拉近项，六景 S 47.36%，相对 E50 和同预算 repl 增加 2.02 和 1.28 个百分点。地面双基线条件首次满足，但模拟新设备 AUROC 49.35%。原目标 clean 86.62%，六景 70.98%。目前仅有同一首种子的源端代理证据。

## 三种子复核与同族近邻

[更新的交互表](../PAMF_E50_OPEN_COMPARISON_20261229.html)可切换 R31 至 R37。所有训练均严格继承对应种子的六类原版 E50。同一行先固定地面代理、仿真特征和原目标七景预测，再在独立 CPU 进程内评分。各组结论区分地面验证、模拟新发射机与原目标域闭集。三批共 24 行，28224000 次原目标预测，均未向原版训练回流。

- [R35](../../automation_reports/CV-SincNet/20261229-phase1-pamf-e50-virtual-ratio-wisig-m8-r35/report.md) 的两个追加种子均未复现 weakpull 对 S 的改善。01、02、03 相对同预算续训变化依次为 +1.276、−0.244、−0.091 个百分点。三种子平均 S 为原版 51.816%、repl 52.032%、weakpull 52.346%，双基线要求未通过。低权重虚拟距离比与打乱配对的成员 AUROC 同为 49.244%。
- [R36](../../automation_reports/CV-SincNet/20261229-phase1-pamf-e50-virtual-delta-wisig-m8-r36/report.md) 在同族近邻中共享或独立抽取信道扰动。共享扰动时跨接收机的差向量方向较稳定，训练末轮余弦 0.612；独立时降至 0.070。对独立于训练的模拟设备遍历 30 个有序接收机方向，E50 同机与同族异机的星地均方根距离为 0.5304 和 0.5327，dcross 为 0.5154 和 0.5177。
- [R37](../../automation_reports/CV-SincNet/20261229-phase1-pamf-e50-virtual-contrast-wisig-m8-r37/report.md) 优化同机环境波动与同族差异的比值，加入三组新设备检验。主对照 eratio 的新模拟 AUROC 为 49.815%，对照 eflip 为 49.851%。强权重 ehigh 的 AUROC 为 51.584%，拒识率仅为 5.309%，沿用原版阈值也只有 15.679%。原版拒识率 59.506%。这一退步包含嵌入整体收缩。R37 没有候选通过全部条件，不以目标域准确率提升替代开集考核。

### 和 OSR 的衔接

[OSR 的 R160 联测](E:/type10-7/automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r160/report.md)是另一个已曝光开发面板的系统级参照。沿用 R88 提名和 R156 拒识判据，将拒识恢复路从 DURA 换到对齐版 PGT2-E，26 台时 AUROC 由 72.61% 变为 71.79%，多正确接受 152 条，同时多误收 109 条未知。这和 R33 原窗 PGT2 前置恢复的接入位置、接收窗、设备集合均不同，不作为 PAMF 训练反馈。新模型仍待地面条件合格后再联测。

## 同景任务与干净前导

[交互式原版和续训配对结果](../PAMF_E50_OPEN_COMPARISON_20261229.html)已收录 R31 至 R41。R38 至 R41 每批 8 行，均从首种子完整 E50 学生和联合分类头重新分叉，追加 666 步，未加载上次实验派生权重。原头与骨干均更新，累计完成 37632000 次原目标直接识别，按行固定预测并独立评分。六景均值不含 clean，原目标每景共 168000 条，所有版本包含两组原始人群和七个视图。新实验没有使用 OSR、Phase2 或 PGT2 的输入与分数作为训练或晋级反馈。

- [R38 同景匹配](../../automation_reports/CV-SincNet/20261229-phase1-pamf-e50-open-boundary-wisig-m8-r38/report.md) 同一场景在两个接收机和两个日期上构造五条参考、三条查询，仅用原真实 L 的 5400 条模拟额外视图。brepel 加 0.005 倍拉近项和 0.015 倍最强异机排斥项。真实六景 S 从 E50 的 45.336% 提到 49.099%，相对同预算 repl 的 46.080% 各景均有正差。原目标 clean 86.642%，六景 71.155%。R37 开发集上成员 AUROC 48.704%，R 58.302%。未达完整迁移条件。
- [R39 接纳保护](../../automation_reports/CV-SincNet/20261229-phase1-pamf-e50-open-protection-wisig-m8-r39/report.md) 同包原版最高分约束把模拟 R 从 cbase 的 51.42% 提至 cguard 的 60.03%，但模拟 A 由 14.51% 降至 11.60%。cguard 与交换身份的 cflip 模拟 AUROC 为 48.66% 和 48.69%。
- [R40 同包蒸馏](../../automation_reports/CV-SincNet/20261229-phase1-pamf-e50-clean-geometry-wisig-m8-r40/report.md) 干净与加扰后模拟查询严格配对。原版成员 AUROC 加扰前 49.064%，加扰后 48.750%。短训练字段解析响应加扰前 55.484%，加扰后 49.738%。这些诊断只说明当前模拟发射机的可观察性。
- [R41 短前导监督](../../automation_reports/CV-SincNet/20261229-phase1-pamf-e50-shortfield-wisig-m8-r41/report.md) 所有版本满足真实地面双基线条件，均未通过完整迁移检验。spool 的原目标 clean 与六景为 86.649%、71.144%，模拟成员 AUROC 48.678%，低于同族交换的 48.699%。在相同干净模拟任务、相同输入记录数下，5 条支持与单包查询时短前导和 E50 的同族成员 AUROC 分别为 55.48% 与 49.06%。两侧各 33 条时分别为 81.27% 与 52.38%。多包查询要求按已知模拟身份合并，只用于诊断，主评价依然用单包。

下一步定位原始 PAMF 对虚拟近邻的表示在哪个环节变弱。使用原始 E50、同包与相同任务，先检验联合头方向和正交补空间、时域、PA、SIG 及其他分支的可观测性，以强于负对照的证据指导开集训练，保持原版默认头和骨干联合更新。108 台模拟设备自 R37 起已经进入开发，独立迁移需另用固定的新硬件抽样，再按地面判定结果安排真实未注册设备的系统联测。

## 默认改为 E50 追加 25 轮

用户在 R43 所有训练行冻结后指定延长续训。自 R44 起，新增 PAMF 优化版本从已核实的原始 E50 联合学生独立出发，追加 25 轮至 E75。每轮 222 步，新增 5550 步，累计 16650 步。原体制的冻结审计不新增更新。R31 至 R43 中已有 E53 结果按原 3 轮预算保留，作为短训配对，不改标或串接。原始 E50、同预算 REPL 和机制消融均保留，原头联合更新，验证和原目标七景仍按每行冻结后独立评分。

[R42 分支诊断](../../automation_reports/CV-SincNet/20261229-phase1-pamf-e50-branch-audit-wisig-m3-r42/report.md) 的参考响应投影在三个种子的模拟星地成员 AUROC 平均 52.87%，原始表征 49.50%。单独使用它在地面六景的 AUROC 约为 50.53%。[R43 首轮组合](../../automation_reports/CV-SincNet/20261229-phase1-pamf-e50-reference-open-wisig-m8-r43/report.md) 将正交参考方向占比设为 1% 后，模拟星地 OSCR 较同权重原生读出更高，真实地面 S 低 3.04 个百分点。仅 0.25% 版通过地面双基线，尚无完整迁移通过。新预算保留不同机制和同配方短训参照，采用 25 轮完整余弦日程。

## E75 三种子复验与参考条件（2026-12-30）

[交互对照表](../PAMF_E75_OPEN_COMPARISON_20261230.html) 可切换模型、种子、场景与输入条件。[R44](../../automation_reports/CV-SincNet/20261229-phase1-pamf-e75-long-open-wisig-m8-r44/report.md) 至 [R47](../../automation_reports/CV-SincNet/20261230-phase1-pamf-e75-paired-seeds-wisig-m8-r47/report.md) 完成四批共 32 次独立 E50 至 E75 续训，含同预算 REPL。每行 25 轮、5550 步，合计新增 177600 次更新。每行原目标 168000 条、七景，合计 37632000 条次。所有新版本均保留三视图原识别器和默认分类头联合训练。

- [R44](../../automation_reports/CV-SincNet/20261229-phase1-pamf-e75-long-open-wisig-m8-r44/report.md) 的 8 组配方相对各自 E53，地面 S 均增加，但已知正确接收都下降。rstrong 通过地面双对照，模拟拒识较 E50 下降 6.27 个百分点。
- [R45](../../automation_reports/CV-SincNet/20261230-phase1-pamf-e75-unknown-guard-wisig-m8-r45/report.md) 增加模拟未知过线惩罚，有助拒识。直接拉高模拟已知得分又会增加误收，强保护下的模拟未知拒识只有 26.39%。
- [R46](../../automation_reports/CV-SincNet/20261230-phase1-pamf-e75-real-protection-wisig-m8-r46/report.md) 提高真实同身份跨接收机拉近权重，首种子 4 行通过地面与模拟联合条件。R47 固定 p60a/b/c 和同预算 REPL，扩到第二、三个原始种子。每个配方只有首种子通过联合条件。主对照 p60b 三种子地面同景 S 从 51.82% 到 56.58%，原目标 clean 从 86.92% 到 87.04%，星地六景从 70.58% 到 70.89%。
- [R48](../../automation_reports/CV-SincNet/20261230-phase1-pamf-frozen-new-devices-wisig-m3-r48/report.md) 在新生成的 24 组共 864 台设备复验。p60b 的模拟库外拒识提高 14.00 个百分点，库内正确接收下降 2.54 个百分点，成员 AUROC 50.86%。正确却被拒增加 8.21 个百分点，超过六选一正确率 5.67 个百分点的净收益。
- 复用已评分的源 V 输出后发现，干净建库、星地查询时，原版 S 为 45.69%，p60b 为 38.23%。两侧同景时的收益未转移到这种设置。原版保留干净库及原阈值，只对查询用 R33 的历史 PGT2 输出，S 为 81.70%。PGT2 曾由研发面板选版，单列描述，不反馈训练或晋级。

当前保持原版。后续优化需同时检查原版与同预算对照、同景与干净参考、地面已见身份与独立模拟身份、已知正确接收与未知拒识、原目标域分类准确率和宏 F1。R48 的 24 组新模拟设备在这次复验后视为已曝光开发资料。尚无跨种子联合达标的新 PAMF 交付 OSR。

### 训练源参考条件与下一批接口

[R49](../../automation_reports/CV-SincNet/20261230-phase1-pamf-clean-reference-audit-wisig-m3-r49/report.md) 仅用原始 L 的冻结特征复演 5550 个任务，不更新模型。同一套 1% 参考读出和原始 L 阈值，E50_open 至 p60b 的同景 S 从 51.72% 提高到 56.90%，干净参考 S 从 47.76% 降到 37.09%。两个方向在三个种子一致。干净参考时，正确排第一但没过阈值的比例从 32.33% 增至 43.42%。

[OpenEpisodes](../../experiments/pamf_open_ground/reference_open.py) 现支持 `clean_fifths`，在 p60b 或 p60c 的完整 5550 步训练任务中使用。[分配方式](../../experiments/pamf_open_ground/mixed_reference.py) 按每景每 5 次任务划分，`1/2/3/5` 分别表示 20%、40%、60%、100% 的任务使用干净参考。默认值 0 保持原有配方。持续使用相同的 18 条星地查询和独立的 42 条合成输入。四种比例已核对查询不变，尚未训练。恢复研究后可从原版 E50 独立分叉，主比较检查干净参考时正确拒绝与已知保留能否同时改善，并保留原同景判据、原目标分类和模拟拒识对照。新配比尚未登记训练队列，也未设置自动启动。
