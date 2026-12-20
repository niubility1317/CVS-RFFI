# R151　逐窗动作监督与独立复残差

[固定矩阵](experiment.json) · [事件](events.jsonl) · [上轮](../20261219-phase1-iq-peak-margin-wisig-lora-m128-r150/overview.md)

## 主方案与比较

主方案 WAC63 对 PDV4、RFD25、LCF1 和 CPK63。八个继承组全量纳入，组首 0、8、16、24、32、40、48、56 对应本侧相同编号的 CPK 生成器。每行另对同组旧的 CPK 半量 D、时域 B 和监督增益 H。相对 PDV4，两侧受扰六景都严格提高且干净各自下降不超过 0.25 个百分点，作为单版本通过条件。报告设备净变化、原包与基底分歧、新增候选覆盖、各场景纠回及误伤，接收机配对重采样 20,000 次。固定已曝光 20% 实采接收机面板，WiSig 每景 33,600 包，LoRa 每景 6,000 包。每行干净加六景固定后独立评分。历史 776 个版本，每侧 51,680 对。

## 矩阵

每个生成器都冻结原有 PDV4 和两条复修正分支，丢弃旧增益模块。A 用波形、冻结 PAMF 的类别间隔、保真和成对类别偏移。B 加入每窗独立的信道与噪声分路动作目标。C 对比 B、A，以严格配对目标共同求解两个系数。D 在 C 上按分支能量及可辨识性加权，并比较线性组合的实际修正误差。E 在 D 上增加同包同信道双噪声动作差分。F 新增相对原两路做实系数投影消减的复残差，保留四个基底方向保护。G 在 F 上对原包和基底判断分歧时的可靠正确端加间隔保护。H 在 G 上单独用原始基底参考峰索引对当前候选重算响应，逐段估计身份影响并为峰竞争加入带方向的软间隔损失。重点比较 B 对 A、C 对 B 和 A、D 对 C、E 对 D、F 对 E、G 对 F、H 对 G 和 A。按八组同读出等权汇总。H 对应的逐组差值也单列。

## 数据与训练

只用 R148 本侧八个分片的第 4 块（从 0 计数），对应 1,200 个源 U 物理包，与 4,800 个生成器训练包及其伙伴隔离。该组曾用于已丢弃的 R150 增益，不作为独立留出。每包 18 条信道各两份噪声及一次干净控制，低郊 8、低城 12、其余四景各 4。每行 43,200 次受扰和 1,200 次干净，共 600 步、每步 36 对加两个控制。AdamW 0.0006 余弦降至 0.000025，权重衰减 0.002，梯度范数限 1。每组八头分别初始化、独立参数与优化器，共享部分采用相同初值。动作头种子 2026124401、顺序 2026124404、噪声缓存 2026124111。另用独立留出 300 包分析同信道换噪声和局部增益贡献。

WiSig Main 三视图 E50 和 LoRa Full 原六段 E112 分别冻结。两侧样本、教师、权重和统计隔离，U 身份隐藏，V 和目标不拟合。推理时只读受扰单包 IQ，不输入干净参考、模拟器参数、PAMF、另一份噪声或其他包。所有组和行在访问测试前固定，真实测试不用于选模、调参、选择性重跑。

## 发布

代码 b74d7c7e67fd22d39f08386198222dffd842eb3e。N607 GPU 0 至 7 按当前容量自动分配，至少空闲 6,144 MiB 且原有 Python 计算进程少于两个，每卡本任务最多一个 GPU 进程。真实权重无查询检查通过后转入训练、预测、独立评分。技术失败、非有限、数据契约冲突、输出碰撞时停止新派发，保留其他健康任务。保存训练历史、权重、动作统计、七景预测、逐行评分和分组报告。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261220-phase1-iq-window-action-wisig-lora-m128-r151-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261220-phase1-iq-window-action-wisig-lora-m128-r151`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261220-phase1-iq-window-action-wisig-lora-m128-r151-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261220-phase1-iq-window-action-wisig-lora-m128-r151-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py window_action > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261220-phase1-iq-window-action-wisig-lora-m128-r151-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py window_action > independent.log 2>&1 < /dev/null &`。
