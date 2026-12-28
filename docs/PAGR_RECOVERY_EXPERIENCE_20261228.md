# PAGR 继承优化的实验证据与使用方法

2026 年 12 月 28 日。WiSig Main 与 LoRa Full 独立训练、校准、选择和测试。两侧的共同点是实验问题与实现，任何样本、先验、参数和选择状态都只在本侧使用。

## 先保留已验证的解

WiSig 从对齐窗 [PGT2 E](../automation_reports/CV-SincNet/20261228-phase1-wisig-crop24-cde-m3-r01/report.md) 开始。LoRa 从全长已对齐的 [PGT2](../automation_reports/CV-SincNet/20261223-phase1-pgt2-paper-wisig-lora-m20-r01/report.md) 开始。每侧严格加载完整权重和原增益配方。父模型独立冻结，所有续调版本在第一次更新前均要复现本侧父输出。原效果、模型、历史窗口和开发面板曝光情况随父版本保留。

| 以往观测 | 如何用于后续优化 | 如何发现再次失败 |
|---|---|---|
| [WiSig 旧窗消融](../automation_reports/CV-SincNet/20261223-phase1-pgt2-paper-wisig-lora-m20-r01/wisig_analysis.md)中观测校正和主干分别带来 4.939、4.024 个百分点，逐包线性增益相对固定增益仅有 0.043 个百分点 | 保留原前端、主干和不对称编辑。区分增益调节与改变实际编辑方向 | 看 GAIN、READ、JOINT、ALL 相对父模型的新增纠回与误伤，单列末端编辑收益集中的 TX 和 RX |
| [补偿后去初估](../automation_reports/CV-SincNet/20261228-phase1-wisig-crop24-noalign-s2026122201-r01/report.md)使 WiSig 六景从 80.613% 降到 75.927% | 在生成阶段一次扣除公共延迟，保留 E 的完整初估和原生自适应处理 | 记录初估、TC1、父输出和最终输出的独立源 V 判决。删除整个前端的损失无法单独归因于定时 |
| [DURA 与实增益串联](../automation_reports/CV-SincNet/20261210-phase1-dura-realgain-stack-lora-wisig-s2026121061-r02/report.md)的两种顺序均未给两侧带来稳定增量。LoRa 同侧专训 [R69 半剂量](../automation_reports/CV-SincNet/20261210-phase1-lora-r69-realgain-local-stack-s2026121067-r01/report.md)前置仅净增 8/3,600，配对区间跨零 | 实谱增益仅修正原生残差。复用 DURA 两次反投影、每段两步 CG，估计本包响应，写入量从零起。两项分开和联合测试 | 以同一父输出为对照，观察额外修正是否能挽回双方共同的错认，并保住原有纠回 |
| [LoRa 识别器交叉诊断](../automation_reports/CV-SincNet/20261214-phase1-lora-pawr-cross-s2026092702-m9-r02/report.md)中，历史实增益与 E104 组合得到 82.2967%，直接换到 E112 只有 55.5822%。[按 E112 重拟合](../automation_reports/CV-SincNet/20261214-phase1-lora-pawr-refit-s2026092702-m2-r01/report.md)后达 73.1100% | 保留当前 E112 三个读出，02 用于本侧训练指导，01 和 03 只作冻结检验。历史 E104 结果保留原身份 | 比较三份读出的配对差、离散度与最弱接收机，分开报告识别器和恢复器贡献 |
| [R133](../automation_reports/CV-SincNet/20261219-phase1-iq-edit-risk-wisig-lora-m32-r133/overview.md) 和 [R149](../automation_reports/CV-SincNet/20261219-phase1-iq-local-fusion-wisig-lora-m128-r149/overview.md)显示低噪声损失、可靠回退和新增纠回需要分别验收。LCF1 在两侧的变化方向不同 | 固定参考，允许零修改。以干净方向和原有成功判决保护学习增量。源端选型只在本侧进行 | 分开评估零改动、已有成果再丢失、候选本身缺乏有效修正和动作选择错误 |
| [本次大教师](../automation_reports/CV-SincNet/20261228-phase1-pagr-teacher-wisig-lora-m28-r02/report.md)的 LoRa 基础版使源低城区波形误差从 1.434 降至 0.009，准确率反而从 44.33% 降至 26.33% | 保留原 PAGR 知识，把新机制放入增量和独立对照。训练波形损失只解释物理变化 | 同窗原模型和同求解器原模型分别评价。报告 clean、六景、最弱分组、三读出及代理未知间隔 |

## 把改判拆成四个互斥事件

对同一包、同一视图和同一冻结 PAMF 读出，按直接识别、父 PAGR、续调版本的顺序，把是否正确写成三个二进制位。统计六景时，三次读出只代表同一个物理包的三个判决。

| 编码 | 含义 | 相对父模型 |
|---|---|---:|
| 001 | 原信号和父模型都认错，新版纠回 | +1 |
| 101 | 原信号正确，父模型误伤，新版救回 | +1 |
| 010 | 父模型已经纠回，新版再次丢失 | −1 |
| 110 | 原信号与父模型都正确，新版误伤 | −1 |

其他四种情况对父模型净变化为零。净纠回为 001 加 101 再减 010 和 110。已有纠回保留率为 011 除以 010 与 011 之和。[评分后分解程序](../experiments/rec_teacher/parent_changes.py)用同一场景与种子的父模型原记录复核三个正确数和总分母。按接收机整组重采样 10,000 次，每组保留全部场景与读出。区间只描述本面板分散情况。另报相同求解器的父模型，隔离浮点路径变化。

## 现行实验

- [WiSig 独立继承实验](../automation_reports/CV-SincNet/20261228-phase1-pagr-inherit-wisig-m6-r02/report.md)
- [LoRa 独立继承实验](../automation_reports/CV-SincNet/20261228-phase1-pagr-inherit-lora-m6-r02/report.md)

历史分组只供诊断。具体 TX、RX、目标正确性或场景真值均不作为训练和部署输入。源端使用合法 L 身份、隐藏身份的 U 和独立 V。正式查询成绩不回流调参、优先级或选择性重跑。各侧全量六景分别达到 85% 后才交接 SCALR 与 OSR。
