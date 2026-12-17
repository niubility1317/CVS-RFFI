# 无新增噪声时的恢复响应与复滤波学习

[模型、训练命令及路径](experiment.json) · [运行事件](events.jsonl)

## 预登记问题

使用 r91 留出源干预发现的结构化误差，比较输入减噪和直接预测恢复响应在识别上的差异。所有行均学习两种坐标的复滤波，分别消融结构化损失与同侧冻结 PAMF 软判断监督。没有用 r91 测试结果重排任何行。

| 版本 | 训练与输出 | 共享拟合组 |
| --- | ---: | ---: |
| NRT0 | 基础配对，减噪后二次恢复 | NRT0 |
| NRT1 | 基础配对，直接响应 | NRT0 |
| NRT2 | 基础配对，四分之一步响应 | NRT0 |
| NRT3 | 基础配对，局部一致性 | NRT0 |
| NRT4 | 结构化残差，减噪后二次恢复 | NRT4 |
| NRT5 | 结构化残差，直接响应 | NRT4 |
| NRT6 | 结构化残差，四分之一步响应 | NRT4 |
| NRT7 | 结构化残差，局部一致性 | NRT4 |
| NRT8 | 冻结 PAMF，减噪后二次恢复 | NRT8 |
| NRT9 | 冻结 PAMF，直接响应 | NRT8 |
| NRT10 | 冻结 PAMF，四分之一步响应 | NRT8 |
| NRT11 | 冻结 PAMF，局部一致性 | NRT8 |
| NRT12 | 残差与冻结 PAMF，减噪后二次恢复 | NRT12 |
| NRT13 | 残差与冻结 PAMF，直接响应 | NRT12 |
| NRT14 | 残差与冻结 PAMF，四分之一步响应 | NRT12 |
| NRT15 | 残差与冻结 PAMF，局部一致性 | NRT12 |

## 训练

从同侧源 U 排除之前校准使用的物理包和配对包，包括 r87 至 r90 的 1,600 包。每侧再按五台源接收机各抽 320 包。每包 12 个普通叠加、2 个附加低郊、4 个附加低城、6 个同信道噪声重绘与 1 个干净对照。每批 24 对同信道输入及 52 条其他观测，接收机各 20 条。6 轮、每组 2,400 步，固定末步，模型种子 2026123002，抽包种子 2026123001。

记 y 为受扰输入，s 为相同物理包相同信道且无本次新增噪声的接收信号，G 为冻结 SFD11。两个精确监督目标是 y−s 和 G(s)−G(y)。网络只从 y 及其派生的 SFD5、SFD11 冻结估计计算条件复滤波系数。按 32 点组织时域及单位正交频谱，分别聚合相邻与整包信息。两个分支仅交换整体表示。接收端噪声从 SFD5 的原估计开始更新，输出端响应从零开始。共 18,295,156 参数，训练 756,992 个参数。

基础损失为两项能量归一化误差及同信道配对差损失。结构化组额外约束 32 点区间中残差与对应信号的相干投影和延迟 1、4、16 点的残差相关。引导组使用冻结读出器，干净参考与 G(s) 一致时按两者置信度混合其软预测与 G(y) 参照，冲突时使用 G(y)。只对预测的直接波形以 0.02 倍对数平滑 KL 反传。微批 25，梯度按整批分母累积。两侧各自的 PAMF、上游恢复器和归一化保持不变，不读 U 标签和目标样本训练。

第一输出为输入减去所估噪声后重新执行 G，第二输出为 G(y) 加预测响应，第三输出仅加四分之一预测响应。第四输出根据第二次恢复相对 G(y) 的位移和预测响应在 64 点块上的一致性做局部插值。四种输出均仅用同包 IQ。源域额外读取 s 计算对照，正式推理不含模拟信息。

## 评价与执行

WiSig 每景 33,600 个实测物理包，LoRa 每景 6,000 个实测物理包，六种受扰环境由模拟器叠加，同一个包重复用于七景。六景正确数分别除以 201,600 和 36,000，两侧准确率各占一半。干净包单独计分。以下准确率单位为 %，差值单位为百分点。相对每个指定对照，要求两侧受扰六景都提高且各自干净下降至多 0.25 个百分点。表中“是”只表示本次点估计达到这条预设规则。面板已用于开发，单训练种子。

每侧 16 行，预先固定 TC1、PR5、CFX5、BIP2、BIP12、SFD4、SFD5、SFD11 及全部 16 条 NRE，对参考和内部各项共 504 组配对。每行固定七景预测后分别独立评分。以 SFD11 为首要对照，同时检查固定平均、低城、低郊与干净保持。接收机整簇抽样 20,000 次。无按性能早停、热改或目标选模。

提交 c7fd769ae27bf71e4d2f0fe5f9c48767f0f2b161。环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-noise-response-wisig-lora-m32-r92-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261217-phase1-iq-noise-response-wisig-lora-m32-r92`、评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261217-phase1-iq-noise-response-wisig-lora-m32-r92-scores`。全部在 N607 进行，0 至 7 卡，每卡最多一条本任务训练或预测，启动前至少剩余 9,600 MiB，计入其他工作最多两条 Python 计算作业。真实权重无查询校验后自动继续。合同错误、输出冲突或技术失败即停止新派发并保留健康作业。输出包括数据分片、权重、源诊断、七景预测、动作统计、分层纠错与独立评分。

调度命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-noise-response-wisig-lora-m32-r92-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py noise_response > controller.log 2>&1 < /dev/null &`，独立评分命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-noise-response-wisig-lora-m32-r92-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py noise_response > independent.log 2>&1 < /dev/null &`。
