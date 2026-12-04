# PAMF／DURA 投稿补充：复现与对照口径

本表汇集已经登记的主划分设置及本次补充实验。各结果以对应 run 的实际配置、checkpoint 和评分文件为准；历史开发基准曾参与方法选择。

| 项目 | 可复现设置 | 原始依据 |
|---|---|---|
| 主划分与标签 | 六类；源 RX `[1,3,4,6,8]`、D1–D3；`L_s=6300`、`U_s=56700`、`V=27000`；划分 seed 392005；U 的 TX 标签隐藏。 | [三视图实验方案](PAMF_REPL_SHUFFLED_VIEWS_20261027.md) |
| 固定测试 | cross_rx 126000 条、cross_both 42000 条；每个群体均报告 clean 和六个 practical 视图；每行全部预测冻结后独立评分。 | [完整样本补充 run](../automation_reports/CV-SincNet/20261204-phase1-dura-full-cohort-m3-r01/report.md) |
| 主模型 | 三视图 SIG-TIME，六类参数量 232993；局部固定排列 `[0,5,3,6,2,1,4,7]`；默认分类头与骨干联合训练。 | [方法定义](PAMF_METHOD_DEFINITION_20261027.md) |
| 完整 PAMF 日程 | 固定 E50／11100 更新，按 20＋10＋20 段执行；E1–13 仅 L，E14–20 普通 PL，E21–50 完整 REPL；L/U 批量分别 128／256。 | [实际八种子结果](../automation_reports/CV-SincNet/20261027-phase1-pamf-repl-shuffled-views-m16-r02/results_analysis.md) |
| 伪标签及损失 | 学生自身 eval 硬伪标签阈值 0.95；完整 REPL 的 U 总权重 6、LS 0.01、ordinary/raw KL 权重 1；浅中层对比权重 0.1，联合特征对比权重 0.05。 | [机器可读配方](../configs/pamf_ssl_trisigtime.json) |
| 配对及梯度 | 同伪身份、跨 RX 的 MixStyle 概率 0.5、Beta 参数 0.1；接收机特征外推 alpha 0.25；按参数组将 U/L 梯度范数比限制在 1。 | [机器可读配方](../configs/pamf_ssl_trisigtime.json) |
| 优化与检查点 | 主表登记 AdamW、基础学习率 0.0002，保留各段优化器重置和原学习率日程；固定最终 E50。源 V 不更新该次模型，也未用于从 E50 轨迹中挑选检查点。 | [主表注册矩阵](../automation_reports/CV-SincNet/20261027-phase1-pamf-paper-completion-m119-r03/experiment.json)、[三视图实验方案](PAMF_REPL_SHUFFLED_VIEWS_20261027.md) |
| 同排列监督与普通 PL | 同排列监督保留有标签完整骨架；普通 PL 使用自然顺序、阈值 0.95 和权重 1。各自与完整 PAMF 的三个匹配识别器种子接同一原 DURA。 | [完整样本补充 run 的既有结果](../automation_reports/CV-SincNet/20261204-phase1-dura-full-cohort-m3-r01/report.md) |
| 原 DURA | R69 两阶段、266951 参数；两次 prior、四次 CG；以源 IQ 配对误差＋0.05 倍多尺度谱误差＋从 1 降到 0.1 的对齐蒸馏训练，原 R65 父谱系成本另报。 | [DURA v1.0](DURA_V1.md) |
| 新 DURA 重训 | 三个独立 G 种子，各从零完成八阶段、每阶段 E20／4940 更新；共用源 IQ 与既有信道实现，每个 G 配三个固定 PAMF。新谱系与原版历史 R69 的训练实现分别标注；目前一条在训练，两条等待资源。 | [前两条重训 run](../automation_reports/CV-SincNet/20261204-phase1-dura-f0-replicas-m2-r01/report.md)、[第三条重训 run](../automation_reports/CV-SincNet/20261204-phase1-dura-f0-extra-s04-r01/report.md) |
| STAR B | 100 轮；L/U 批量 32／256；双 Adam 优化器学习率 0.001／0.01，warmup＋cosine；同 TX 跨 RX 对比权重 0.20、温度 0.15，后期真实标签 CE 系数 0.30。 | [STAR B 注册矩阵](../automation_reports/CV-SincNet/20261127-phase1-star-b-practical-m57-r01/experiment.json)、[实验报告](../automation_reports/CV-SincNet/20261127-phase1-star-b-practical-m57-r01/report.md) |

低标注实验的标注成本应同时报告训练和验证标签。稿件所述 1% 设置为 630 条有标签训练记录及 27000 条有标签验证记录；投稿前逐行核对这些验证标签是否参与过历史超参数或架构选择。固定 E50 仅说明上述三视图 run 的 checkpoint 选择，历史实验的其他选择用途应按各自证据说明。

一个待修正文档差异：`pamf_ssl_trisigtime.json` 的梯度保护子项写作 `unchanged_native_Adam`，而主表 run 登记为 AdamW，训练适配器 `experiments/cric_dura_comparison/f_optimizer.py` 作用于 `torch.optim.AdamW`。论文写明 AdamW 时应以运行版本和实际配置核对为准，勿直接照搬该字符串。

## 独立接收机验证的输入核查

Full WiSig eq 原始集合已验证，但新的留出测试身份与物理角色尚需冻结。本次只读取既有元数据和历史记录，尚未打开候选接收机的模型测试数据。相对现有 ManySig、ManyRx、ManyTx 和 SingleDay 的接收机名单，`11-10`、`14-14`、`24-12` 均不在这四份 compact 名单中；其中 `11-10` 和 `14-14` 对原六个 TX 的可用计数均为零，`24-12` 的旧类 TX `14-10` 跨四日共 21 条。`13-13`、`2-20`、`8-13` 已出现在 SingleDay 的接收机名单，需核对具体日期及历史记录角色；`24-1`、`3-2` 已作为 Phase3 开发接收机，`24-18` 是正式保留接收机。

因此当前已有信息足以指出候选输入和样本量限制，真正独立的 PAMF／STAR／PAMF＋DURA 新接收机比较仍待完成数据角色与历史曝光核查。数据来源为 `local_artifacts/pamf_phase2_full_eq_validation_20261029_r02/counts.json`、`local_artifacts/pamf_phase3_full_pool_20261029_r01/compact_receiver_headers.json` 与 [项目协议](PROJECT_PROTOCOL.md)。
