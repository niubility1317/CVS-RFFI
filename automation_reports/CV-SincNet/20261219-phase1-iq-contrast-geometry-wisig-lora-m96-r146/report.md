# R146　分段身份变化、噪声差分和原包保护

[矩阵](experiment.json) · [状态](events.jsonl) · [R145](../20261219-phase1-iq-candidate-teacher-wisig-lora-m96-r145/overview.md)

## 固定对照

主方案 CGE47 对同种子 PDV4、同生成器 CKD47、NPR46。达标要求两侧六景准确率均超过 PDV4 且每侧干净下降至多 0.25 个百分点。记录低郊、低城、干净、逐类净增及误报、原包和基底仅一方判对及两者同对同错的损益。记录候选覆盖及原包独对、此前均错集合。每侧按接收机配对重采样 20,000 次，按侧及等权报告差和区间。已曝光面板不用于调参、挑选训练权重或选择性重跑。

R144 的 NPR40 为此前主比较所用生成器。六组始终固定该生成器、PDV4 及同侧冻结 PAMF。训练增加同侧原生分段预测，WiSig 一个 256 点窗口，LoRa 按本侧训练期统计和单包 DSP 提取六个 256 点窗口。推理只接收当前包的受扰 IQ，不加载识别器、其他包、干净参考或模拟器参数。每侧使用同侧样本、统计、分片及权重，严格加载并移除旧选择器。WiSig Main 三视图 E50、LoRa Full 六段 E112 默认头均冻结。源 U 身份隐藏，V 和测试只在各自允许的阶段访问。只使用 U 生成配对训练。

## 训练机制与预定比较

CGE0 组只监督四路端点和干净参照，不对差向量直接计算方向损失。全组保留共用的标量收益、四状态、条件方向、干净判别和投影读出损失。CGE8 组增加四路同包差向量的角度和相对长度监督。CGE16 组增加同干净包同信道下两次独立噪声造成的二次差分。CGE24、32 组将 CGE16 的特征及投影目标分别改为序列单路、序列与 PA 两路。CGE40 组在 CGE16 上对原包或基底仅一方符合干净 PAMF 判断的源训练行做分层重放，每类缓存最近 384 行，每步每类重抽 8 行，在重放损失中校正自然先验。重放只用于分歧方向训练。

六个训练组按同一读出比较 8 对 0、16 对 8、24 和 32 对 16、40 对 16，使用全八读出平均及 H 单列。每组学习基底、原包、接收时序和细节恢复的六种两两关系，保留八种读出。A 为加权软硬收益，B 为纠回与误伤概率差，C 为改判概率乘条件优劣方向，D 为预测向量与预测干净参照的内积变化，E 为直接预测的归一化投影。F 要求候选对所有其他候选条件优势均为正。G 在 C 基础上要求 A、B、E 同时为正且输入被判为受扰。H 在 G 基础上要求生成候选同时超过原包和基底，原包只需超过基底。没有正收益候选时回退 PDV4。预定对比 H 对 G、G 对 C、F 对 C、D 对 E。留出每侧源 U 300 个包，在六景双噪声上比较真实变化与预测变化、真实干净参照与预测参照的交叉组合、实际排序及交换动作。诊断不进入模型选择。

种子 2026123901，AdamW 0.00035 余弦降至 0.00002，单组 2,400 步。每组 1,200 包，每包 18 条信道，每条信道四轮各两份独立噪声，每批 36 对加 2 个干净控制。每包低郊 32 份、低城 48 份、其他各 16 份。固定步数冻结并自动完成实采测试接收机 20% 面板的干净及六种模拟干扰，每景 WiSig 33,600 包、LoRa 6,000 包。逐行预测全部固定后独立连接真值。每侧 472 个历史参照、48 个新输出，23,784 组配对。

## 发布

代码 0d307644dc0a0a8a8aefb6b1b550470fedfa747b。N607 GPU 0 至 7 按当前容量自动分配，至少空闲 6,144 MiB 且原有 Python 计算进程少于两个，每卡本任务最多一个 GPU 进程。真实权重无查询检查通过后转入训练、预测、独立评分。技术失败、非有限、数据契约冲突、输出碰撞时停止新派发，保留其他健康任务。保存训练历史、权重、动作统计、七景预测、逐行评分和分组报告。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-contrast-geometry-wisig-lora-m96-r146-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-contrast-geometry-wisig-lora-m96-r146`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-contrast-geometry-wisig-lora-m96-r146-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-contrast-geometry-wisig-lora-m96-r146-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py contrast_geometry > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-contrast-geometry-wisig-lora-m96-r146-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py contrast_geometry > independent.log 2>&1 < /dev/null &`。
