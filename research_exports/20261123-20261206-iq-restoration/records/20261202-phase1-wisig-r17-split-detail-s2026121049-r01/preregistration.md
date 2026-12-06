# WiSig Practical 分开训练 Clean 与受扰细节的风险筛查

## 固定方法和训练

原生 float32 [B,2,256]，I、Q。锚点为保持全部三段的冻结 R17。使用来源已核验的 R02／R07／原生分支和固定父本 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02。新候选沿用三级正交 Haar 细节系数，保留原锚点 8 点均值。两套独立权重均从零拟合，同模型架构在两数据集独立训练。真实推理只按每包 R07 方差和接收功率形成的严重度选择头。分界由合法源会话 Clean 99% 分位上包络确定，不使用目标场景标记。较低严重度头相对编辑最多 2.7%，较高严重度最多 5.4%。

6,480 个源 U，15 个会话，每批 96，固定 3 轮 204 步，固定种子 2026121049。Clean 头只接触合法源 Clean，训练其波形、相位二阶差分及锚点保持。Practical 头只接触合法源同包两次 Practical 受扰观测，在已登记的 F-free 点误差、相位二阶差分和同包一致性上加入相对锚点的相位退化惩罚 0.75 与编辑惩罚 0.5。两头独立梯度截断，各阶回归和预测共用冻结观测构造。AdamW 0.0006，固定最终轮。训练与门槛不读取识别器、TX 真值和伪标签、源 V、目标 IQ 和目标统计。真实源无目标检查验证锚点和固定原生接口。

## 暴露与判定

从 14-7 的 24,000 个固定参考 ID 排除本对话之前 600 包与已核验的 stage-readout r02、spectral-components r01、budget-stage r04 盲清单并集。三份额外清单各 1,200 包，重叠去重。早期 22,800 风险诊断包及补集 1,200 包已覆盖全部，当前仅相对列出的近期清单不重叠。 等待本轮两侧全部还原预测冻结后独立 CPU 接入真值。数据历史完全曝光，物理包的选择只依赖上列盲清单、固定种子 2026121051 和注册接收机覆盖。每数据集固定 600 同包，clean 及 Practical 低城区。输入直通、DURA、原生实增益为同条件对照，另报告初版融合、过去合法固定正式 R17 和同次前向锚点。

低城区相对 DURA、原生实增益分别净增至少 6 包且两半各至少 2 包。Clean 对二者分别至多净减 1 包。仅通过对应数据侧扩大到完整七景。遇来源／真实源检查、GPU、预测输出或同包索引不成立时停止对应实验并保留证据。

早期覆盖证据为 dura_real_gain_unified_source_coverage_run.py 的 22,800 与 1,200 补集。 [早期风险评分存档](../20261201-phase1-wisig-unified-source-coverage-s2026120369-r02/report.md)

## 执行

N607 GPU 1，显存可用至少 6144 MiB。FP32、TF32 关闭。Git e28125b5f6c5e334d5f3ed4fc7813a855fcc5320。8 项聚焦测试、P0/P1 复核与曝光字段定点复核均通过。CWD n607-project:/releases/20261202-phase1-wisig-r17-split-detail-s2026121049-r01-release，命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_split_detail_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-split-detail-s2026121049-r01-release/runtime.json，独立输出 n607-project:/runs/20261202-phase1-wisig-r17-split-detail-s2026121049-r01。预期产物有合法源拟合与权重、样本身份和曝光字段、两景冻结预测、源单包时延、同包指标及分组。
