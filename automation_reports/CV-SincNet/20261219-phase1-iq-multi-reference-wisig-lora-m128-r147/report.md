# R147　跨信道参照蒸馏、唯一符合候选重放与第五条修正路径

[矩阵](experiment.json) · [状态](events.jsonl) · [R146](../20261219-phase1-iq-contrast-geometry-wisig-lora-m96-r146/overview.md)

## 主假设与比较

主方案 MCR63 对同种子 PDV4、CGE47 和 CGE23。点估计达标条件为相对 PDV4 两侧受扰六景均提高，干净各自下降至多 0.25 个百分点。记录困难低郊和低城、逐台净增与误报、每一侧及双侧等权。按接收机配对重采样 20,000 次。另计原四路唯一正确者、原四路全错、新生成波形新增覆盖、实际融合保留和对原本正确者的额外误伤。测试面板已曝光，测试结果不用于选模、重训或改变其他行。

WiSig Main 三视图 E50 和 LoRa Full 六段 E112 的 PAMF 各侧冻结。仅使用本侧 U、R141 分片、同侧 PDV4、NPR40 和 R146 中事先定义的完整四路差分基础模型 CGE16。CGE16 使用同物理包及同源噪声库，固定全程 2,400 步，完整严格加载，不用测试选择。每侧单独缓存八个分片，按物理包和噪声下标取样。数据、归一化、初始化及教师权重各自独立，U 真值隐藏，源 V 不参与。实际推理只输入单个当前包，禁止干净参照、其他观测、模拟器参数或识别器输入。

## 八组训练

八组使用相同网络初始化、样本顺序和噪声。组首 MCR0 直接估计同包干净特征，MCR8 增加沿实际和预测候选差分轴的参照误差损失，MCR16 加同信道另一噪声实现的冻结 CGE16 参照，MCR24 改用同信道四份其他噪声，MCR32 换成同场景另一条信道的四份噪声，MCR40 用另一个场景的一条信道四份噪声，MCR48 取四个其他场景各一信道一份噪声。MCR56 在 MCR48 上增加四路中恰好一条符合干净 PAMF 的源训练样本重放。每类保留最近 256 份、每步各抽四份，在额外损失中校正自然类别先验。每组对前一组比较 H 和八读出均值，同时列出 C 以分离纯参照排序。对照由一到四、同信道到其他信道、同景到跨景均固定原始物理 ID，排除当前噪声。

训练同时拟合全体四候选的 16 种符合状态。第五路径在 PDV4 上学习局部和复频域残差，独立预测相对基底的四种正误状态。干净配对、模拟器无噪声对应基底与同侧冻结 PAMF 间隔提供监督，四条原候选都偏离参考时增强修复项，基底符合时增加保持项。A 与 B 分别用原包与基底推断的参照，C 对每对候选排除被比较两端。D 依据四路联合状态边际收益，E 直接输出第五波形，F 在新路径与 PDV4 间选择，G 对四路增加参照方向与干净保护，H 联合五路。报告 C 对 A 和 B、F 对 E、G 对 D、H 对 G 和 F 的组内配对差。

种子 2026124001。AdamW，评估器和第五路径初始学习率分别 0.00035、0.0001，余弦至 0.00002。每组 1,200 个源 U 包、每包 18 条信道、四轮每信道两份噪声，低郊 32、低城 48、其他四景各 16。每步 36 对与两个干净控制，固定 2,400 步。源端 300 包每景双噪声独立检查参照排序、当前噪声和交换动作。七景正式实测使用已曝光的 20% 物理包面板，WiSig 每景 33,600 包，LoRa 每景 6,000 包。每行七景全部预测固定后独立接入真值。每侧 520 个历史参照和 64 个新输出，35,296 组配对。

## 发布

代码 0b49a92e276eec46a21db48760f79cd603efd24f。N607 GPU 0 至 7 按当前容量自动分配，至少空闲 6,144 MiB 且原有 Python 计算进程少于两个，每卡本任务最多一个 GPU 进程。真实权重无查询检查通过后转入训练、预测、独立评分。技术失败、非有限、数据契约冲突、输出碰撞时停止新派发，保留其他健康任务。保存训练历史、权重、动作统计、七景预测、逐行评分和分组报告。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-multi-reference-wisig-lora-m128-r147-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-multi-reference-wisig-lora-m128-r147`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-multi-reference-wisig-lora-m128-r147-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-multi-reference-wisig-lora-m128-r147-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py multi_reference > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-multi-reference-wisig-lora-m128-r147-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py multi_reference > independent.log 2>&1 < /dev/null &`。
