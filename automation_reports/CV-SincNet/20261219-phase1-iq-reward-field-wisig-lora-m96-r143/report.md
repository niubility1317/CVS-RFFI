# R143　固定生成器并拆分保护、纠回与类别偏移

[实验矩阵](experiment.json) · [事件记录](events.jsonl) · [上轮结论](../20261219-phase1-iq-identity-direction-wisig-lora-m60-r142/overview.md)

## 主比较与数据协议

预先指定 RFD47 对同种子 PDV4 和 IDR29。相对 PDV4，两侧受扰六景同时提高且各侧干净下降至多 0.25 个百分点为点估计达标。另对六个生成器等权计算同一规则与其匹配对照的差值，每个接收机先在六个生成器上配对再重采样，报告 20,000 次整簇重采样区间。关注两项主要机制对照，D 对 C 检验限制原判惩罚的效果，H 对 G 检验成对监督。其他对照包含 A 对旧独立头、B 对 A、C 对 B、E 对 D、F 对 E 和 G 对 F。全部输出报告六景、低郊、低城、干净、误伤与净增、逐发射机召回及误报、接收机差异。结果不回流选择父模型、调参或选择性重跑。

WiSig 与 LoRa 各自使用冻结 R142 首行 IDR0、5、10、15、20、25 的生成器，全部为第 2,400 步，基底为同侧 PDV4。直接严格加载每个父状态后移除旧控制器，保留连续频响、逐点补偿和原有生成结构。训练仅使用本侧 R141 的 8 个测量分片和冻结 PAMF 原头。WiSig Main 三视图 E50 与 LoRa Full 六段 E112 严格隔离。源 U 真值、源 V 与目标输入不参与训练，部署只取当前单包 IQ。源端每侧 300 留出包另外检查重绘响应、系数、奖励和身份保持。

## 八种收益头

每组连续八个编号依次对应 A 至 H，组首为 0、8、16、24、32、40。每个头单独估计频响、逐点和直接相加的正负收益，沿用 R142 独立融合。单次前向生成相同的三个候选，所有头的输入、初始化和批次次序相同，各自独立反传和裁剪。原生成器和 PAMF 保持冻结。

- A 使用干净类别软间隔变化和判决变化的等权收益。
- B 只乘基于干净置信度、相反噪声组和无新增噪声参考的可靠度。
- C 在 B 上额外扣除基底首选类软支持度下降的代价，复现原判保护目标。
- D 保留 B，只在基底与干净参考一致时扣原判代价。
- E 可靠度系数保留 0.25 下限，只在从符合干净参考转为偏离时扣四分之一代价。
- F 用干净类别分布与同信道另外半组四次噪声下的 PDV4 分布等权得到软参考，按其期望计算判决和间隔收益。
- G 在 F 上，以基底、两个单支和合成的后验分布做双线性插值，惩罚源批次均值相对原后验均值的总变差，权重 0.25。
- H 在 G 上用同包同信道成对收益差监督，精确局部噪信比变化参与加权，权重 0.5。成对损失排除干净行。

每侧 1,200 个训练包，每包 18 条信道，四轮各两份噪声共 172,800 次受扰曝光和 4,800 次干净曝光。每包低郊 32 次、低城 48 次、其他每景 16 次。种子 2026123701。每步 36 对加 2 条干净，每头 2,400 步，AdamW 从 0.00035 余弦降至 0.00002。

固定已曝光的实际接收机 20% 物理面板，WiSig 每景 33,600 包、LoRa 6,000 包。每行七景预测全冻结后独立评分。每侧 328 条历史与 48 条新增，16,872 组同包比较。

## 发布

代码 02575c8ea9a11e633df6a68db27058cf3540a1ac。N607 GPU 0 至 7 按当前容量自动分配，至少空闲 6,144 MiB 且原有 Python 计算进程少于两个，每卡本任务最多一个 GPU 进程。真实权重无查询检查通过后转入训练、预测、独立评分。技术失败、非有限、数据契约冲突、输出碰撞时停止新派发，保留其他健康任务。保存训练历史、权重、动作统计、七景预测、逐行评分和分组报告。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-reward-field-wisig-lora-m96-r143-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-reward-field-wisig-lora-m96-r143`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-reward-field-wisig-lora-m96-r143-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-reward-field-wisig-lora-m96-r143-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py reward_field > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-reward-field-wisig-lora-m96-r143-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py reward_field > independent.log 2>&1 < /dev/null &`。
