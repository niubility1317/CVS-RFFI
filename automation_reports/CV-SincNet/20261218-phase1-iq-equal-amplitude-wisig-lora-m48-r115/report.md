# 修正方向和步长的交叉检验

[矩阵与路径](experiment.json) · [进程和评分](events.jsonl) · [原始训练预登记](../20261218-phase1-iq-native-detail-wisig-lora-m48-r114/report.md)

## 假设与固定矩阵

原实验的连续融合和局部单选共享冻结网络，二者可能同时改变步长和方向。额外预登记全部四个训练组，分别测试下列六条规则。原结果已知，本次仅用于研发诊断。

| 规则 | 沿用的原始训练 | 读出顺序 |
| --- | ---: | ---: |
| EQA0 至 EQA5 | 干净同判变化 | 单选方向配融合幅度、融合方向配单选幅度、激活区等权、区位平移、双域激活时仅时间、双域激活时仅频率 |
| EQA6 至 EQA11 | 增加联合、序列和直通保护 | 单选方向配融合幅度、融合方向配单选幅度、激活区等权、区位平移、双域激活时仅时间、双域激活时仅频率 |
| EQA12 至 EQA17 | 增加本次扰动和双噪声 | 单选方向配融合幅度、融合方向配单选幅度、激活区等权、区位平移、双域激活时仅时间、双域激活时仅频率 |
| EQA18 至 EQA23 | 仅交换双噪声的扰动监督 | 单选方向配融合幅度、融合方向配单选幅度、激活区等权、区位平移、双域激活时仅时间、双域激活时仅频率 |

沿用每侧 NDT0、NDT6、NDT12、NDT18 原始末步检查点。冻结的源 U 五折网络训练种子 2026123125，原本 2,400 步，每侧均使用各自物理包和识别器。运行前核对元数据及未使用身份或测试真值，推理路径按原样严格加载。诊断目录只读链接原始模型，不另行训练。WiSig Main E50 和 LoRa Full E112 冻结不变。

原局部单选、原连续融合的修正分别为 d₁、d₂。逐个原生复数包，以原 SRK1 输出为中心。把 d₁ 的方向调整到 d₂ 的均方根，以及反向互换。另四种都保持 d₂ 的均方根，依次采用激活区等权、时间和频率窗权重各循环移动四格、仅时间、仅频率。单域干预仅在两域都激活时执行，其余包保留原融合。候选方向长度为零且目标长度非零时使用目标的原方向，汇报回退次数。检查发往 PAMF 前的实际修正量与指定修正量之差，相对于原 SRK1 的均方根，允许 0.00002 乘以一加目标比例。

每个训练组均将原融合减原单选分解为两种步长下的方向差和两种方向下的步长差，主效应各取两条匹配差的平均。另报告对应交互、共同失配纠回、新增误伤、干净和两低景代价、相对 SRK1、RAC30 和 CPR7 的真实测试结果。

WiSig 每景 33,600 个实测物理包，LoRa 每景 6,000 个实测物理包，六种受扰环境由模拟器叠加，同一个包重复用于七景。六景正确数分别除以 201,600 和 36,000，两侧准确率各占一半。干净包单独计分。以下准确率单位为 %，差值单位为百分点。相对每个指定对照，要求两侧受扰六景都提高且各自干净下降至多 0.25 个百分点。按点估计判断是否通过。面板已用于开发，单训练种子。

保留原预登记 19 个参照，增加各训练组的局部单选和连续融合共 8 个。每侧 924 对匹配。各行完整七景预测落盘后独立评分。所有既定行均评测，无测试结果回流或选择性重跑。

## 执行

提交 ded4fa80d7f9e0eeef19bf8c42b3c856ca2de108。N607 八项定向检查和双侧八个父模型状态检查通过。环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-equal-amplitude-wisig-lora-m48-r115-release`，预测 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-equal-amplitude-wisig-lora-m48-r115`，独立评分 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-equal-amplitude-wisig-lora-m48-r115-scores`。GPU 0 至 7，启动前空闲显存至少 8,192 MiB 且已有 Python 计算任务少于二条，每卡本任务最多一条。真实权重检查后自动继续。数据契约、非有限数、幅度校验、技术失败及输出冲突停止新派发，不中断健康任务。保存复用记录、七景预测、源端同判、幅度误差和评分。

调度 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-equal-amplitude-wisig-lora-m48-r115-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py equal_amplitude > controller.log 2>&1 < /dev/null &`，独立评分 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-equal-amplitude-wisig-lora-m48-r115-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py equal_amplitude > independent.log 2>&1 < /dev/null &`。
