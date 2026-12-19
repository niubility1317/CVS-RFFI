# R148　PDV4 独立双路修正、扩充物理包与分离校准

[固定矩阵](experiment.json) · [进度](events.jsonl) · [上一轮](../20261219-phase1-iq-multi-reference-wisig-lora-m128-r147/overview.md)

## 预定比较

主方案 DPC63 相对同种子 PDV4、RFD25、MCR63。成功条件为对 PDV4 在两侧受扰六景均严格提高，干净各自损失不超过 0.25 个百分点。报告逐景结果、原包与基底分歧净增、独有正确判断、原四路均错时的新纠回、向各类净流入和误伤。按接收机同包配对重采样 20,000 次，报告两侧及等权差值。该面板已曝光，结果不回流调参、选择训练权重或重跑。

直接以同侧 PDV0 的 2,400 步权重按 PDV4 规则冻结运行。旧版本的联合选择器和修正权重均未加载。WiSig Main 三视图 E50、LoRa Full 六段 E112 各用本侧数据、统计和冻结 PAMF，U 身份隐藏、V 和目标均不参与拟合。推理仅当前单包 IQ，不输入识别器、干净参考、模拟器参数、接收机标记或其他包。

## 配方和训练

每侧预生成八个分片，共 6,600 个源 U 物理包。生成器原组复用此前 1,200 个包的物理位置，每包 18 条信道 × 四轮 × 两份新噪声。扩充组保留这 1,200 个包，新增 3,600 个包，每包 18 条信道 × 两份新噪声。每台源接收机等量，每个包在扩充组有低郊 8、低城 12、其他四景各 4 次。总受扰曝光 172,800、干净控制 4,800 次不变。分片轮换，每次 36 个噪声对子和两个干净控制，AdamW 2,400 步，学习率 0.0002 余弦至 0.00001。按本包模拟器无噪声观测及原噪声均方根重绘，独立生成同信道两份噪声。频域分支拟合信道修正，时域分支拟合噪声经过基底后的变化，另监督 16 个时窗噪声比。

DPC0 原样本量，DPC8 扩样本量，DPC16 在扩充组关闭生成器 PAMF 监督。其余在 DPC8 上增加独立保护。DPC24 去除原波形、镜像、三次项和相位斜坡方向的残差投影，DPC32 约束输出类别总分偏移及按干净伪类别分组的偏移，DPC40 同时开启两者。DPC48 在此基础上保留段幅再汇聚序列与 PA，DPC56 再增加同信道双噪声的波形和分类分数差分约束。比较组首 8 对 0、8 对 16、24 对 8、32 对 8、40 对 24、40 对 32、48 对 40、56 对 48。报告组内八读出平均、直接相加 C、联合收益 F 和最终 H。

固定生成器后，用另外 1,200 个物理包学习五个候选相对 PDV4 的四种正误关系与改变正误时的条件方向。全部 44,400 行，8 次遍历，共 1,200 步，AdamW 0.0005 余弦至 0.00003。第三组独立 600 个包、22,200 行只做分数校准。按预测收益分 12 个分位区间，将经验净收益不单调的相邻区间合并。校准时七景等权，按物理包汇总残差估计标准误。三组间按物理包和共享信道伙伴隔离。独立留出 300 个源 U 包做机制诊断，未用于上述训练或校准。

A 频域、B 局部、C 两者直接相加、D 半量相加。E 仅在 C 的预测收益大于零时启用。F 在五条候选含完整原包中选最大正收益，G 改用校准后的经验净收益，H 在 G 上扣除一个标准误。均可回退 PDV4 的是 E 至 H。比较 C 对 A 和 B、D 对 C、E 对 C、F 对 E、G 对 F、H 对 G。每个组均实际训练和评测，物理组仅在生成阶段关闭识别器监督。

种子 2026124101，受扰重绘按 2026124111 加分片和块偏移。预测固定的 20% 物理包面板，WiSig 每景 33,600、LoRa 每景 6,000，七景预测全部完成再按行由独立进程评分。每侧 584 个历史参照与 64 个输出，39,392 组配对。

## 发布

代码 4d5eadeb2f62f8d9e3a8f284103ba60490f5fd98。N607 GPU 0 至 7 按当前容量自动分配，至少空闲 6,144 MiB 且原有 Python 计算进程少于两个，每卡本任务最多一个 GPU 进程。真实权重无查询检查通过后转入训练、预测、独立评分。技术失败、非有限、数据契约冲突、输出碰撞时停止新派发，保留其他健康任务。保存训练历史、权重、动作统计、七景预测、逐行评分和分组报告。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-direct-paired-wisig-lora-m128-r148-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-direct-paired-wisig-lora-m128-r148`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-direct-paired-wisig-lora-m128-r148-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-direct-paired-wisig-lora-m128-r148-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py direct_paired > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-direct-paired-wisig-lora-m128-r148-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py direct_paired > independent.log 2>&1 < /dev/null &`。
