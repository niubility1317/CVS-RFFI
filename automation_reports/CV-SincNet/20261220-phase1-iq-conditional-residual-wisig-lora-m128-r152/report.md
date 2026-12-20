# R152　独立复修正、分歧保护和同信道监督

[固定矩阵](experiment.json) · [事件](events.jsonl) · [上轮](../20261220-phase1-iq-window-action-wisig-lora-m128-r151/overview.md)

## 主方案和验收

主行 CNR63 对 PDV4、RFD25、LCF1、WAC63。相对同种子 PDV4，单版本在两侧六景均严格提高且各自干净下降不超过 0.25 个百分点为通过。等权汇总同时报告两侧、低郊和低城、干净损伤、原包与基底四类得失、发射机与接收机集中度、候选新增与丢失覆盖。接收机配对重采样 20,000 次。固定已曝光 20% 实采接收机面板，WiSig 每景 33,600 包，LoRa 每景 6,000 包。每行干净加六景预测固定后独立评分。已有 840 个同面板版本，每侧 55,776 对。测试结果不回流选模、训练、调参或选择性重跑。

## 设计

每侧使用同侧 R150 的 CPK0、8、16、24、32、40、48、56 共八组冻结生成器。所有组均丢弃旧增益，只使用 PDV4 和双路复残差生成器。每组独立拟合八种方法，行号为组首编号加 0 至 7。

A 用 R151 基础波形、冻结 PAMF 间隔、保持和类别偏移损失，增设独立复残差。与同初始化、同批次、同一固定日程的 R151 A、E、F 合并形成有无复残差与有无动作监督的二乘二对照。已有行仅复用已冻结预测。B 新路仅全包保护，C 新路不做投影，D 固定双路系数 0.5 只训练独立残差。原双路均保留既有投影。B、C、D 分别对 A。

E 在 A 上引入分层损失。干净和无新增噪声的基底预测一致时按置信度加权。仅基底判对、两端均对时约束间隔下滑，仅原包判对、两端均错时奖励间隔改善。这里的对错基于同侧冻结 PAMF 的干净代理类，原始身份监督在无噪参考分歧时保留四分之一。F 在 E 上比较两份同信道噪声的窗增益均值和自身增益在当前波形的作用，依据真实噪声能量、配对波形误差和冻结身份间隔有条件收缩，仅对 36 对受扰样本启用。G 在 E 上分别替换时序、时频、PA 和参考响应在联合特征中的贡献，已对样本保护，需纠回时只奖励干净与无噪替换均有利的分支。H 合并 F 与 G。预报 E 对 A，F 与 G 对 E，H 对 E、F、G、A，以及 H−F−G+E 的交互差，均在八组内配对再平均。报告源留出增益替换与四路影响。

## 数据和训练


只用 R148 本侧八个分片的第 4 块（从 0 计数），对应 1,200 个源 U 物理包，与 4,800 个生成器训练包及其伙伴隔离。该组也用于 R150 已丢弃的增益和 R151 头部训练，不作为独立留出。每包 18 条信道各两份噪声及一次干净控制，低郊 8、低城 12、其余四景各 4。每行 43,200 次受扰和 1,200 次干净，共 600 步、每步 36 对加两个控制。AdamW 0.0006 余弦降至 0.000025，权重衰减 0.002，梯度范数限 1。每组八头分别初始化、独立参数与优化器，共享部分采用相同初值。动作头种子 2026124401、顺序 2026124404、噪声缓存 2026124111。另用独立留出 300 包分析同信道换噪声和局部增益贡献。

WiSig Main 三视图 E50 和 LoRa Full 原六段 E112 分别冻结。两侧样本、教师、权重和统计隔离，U 身份隐藏，V 和目标不拟合。推理时只读受扰单包 IQ，不输入干净参考、模拟器参数、PAMF、另一份噪声或其他包。所有组和行在访问测试前固定，真实测试不用于选模、调参、选择性重跑。

## 发布

代码 72bfcb5ec1bf5fd1df1faef3dfc87ffba8fe63c3。N607 GPU 0 至 7 按当前容量自动分配，至少空闲 6,144 MiB 且原有 Python 计算进程少于两个，每卡本任务最多一个 GPU 进程。真实权重无查询检查通过后转入训练、预测、独立评分。技术失败、非有限、数据契约冲突、输出碰撞时停止新派发，保留其他健康任务。保存训练历史、权重、动作统计、七景预测、逐行评分和分组报告。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261220-phase1-iq-conditional-residual-wisig-lora-m128-r152-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261220-phase1-iq-conditional-residual-wisig-lora-m128-r152`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261220-phase1-iq-conditional-residual-wisig-lora-m128-r152-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261220-phase1-iq-conditional-residual-wisig-lora-m128-r152-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py conditional_residual > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261220-phase1-iq-conditional-residual-wisig-lora-m128-r152-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py conditional_residual > independent.log 2>&1 < /dev/null &`。
