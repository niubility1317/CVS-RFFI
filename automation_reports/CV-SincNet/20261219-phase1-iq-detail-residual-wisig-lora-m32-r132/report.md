# 同包复值残差与冻结指纹监督

[矩阵和命令](experiment.json) · [事件](events.jsonl) · [前期证据](../20261219-phase1-iq-branch-calibration-wisig-lora-m64-r131/overview.md)

## 从两路冲突到共同误判

主比较预先固定为 LDR14 相对 PDV4。同一方案在两侧六种受扰场景都提高，且各自干净识别下降不超过 0.25 个百分点，记为点估计达到要求。另列逐接收机配对区间、低郊低城、原先两路都对的误伤、两路都错的纠回、仅一路对时的变化、相对 PDV4 的实际改动幅度和发射机损伤。四种幅度均如实报告，保持同预算对照。

每侧独立使用原始固定噪声 PDV4 和全场景、全人群轮换 NRW25，父权重分别来自本侧 PDV0、NRW24 第 2,400 步，核对实际训练源 U、冻结 PAMF、种子及共同上游。只接收受扰 IQ，通过冻结的 43 候选和两个评分头取得不同的时域恢复。编辑器从主波形、与另一恢复的差、受扰波形对齐后的差、一阶和二阶变化、幅度非线性六组复值基底学习逐点复系数。4 层膨胀卷积的间距依次为 1、4、16、64。末层初始化为零，单位强度下相对 PDV4 的改动均方根软限为 2%。推理无教师、模拟器参数、标签或跨包统计。

每侧 1,200 个本侧训练 U 包，5 个源接收机，每包 9 组信道各配两份噪声，另加自身干净波形。六景各 2,400、2,400、4,800、2,400、2,400、7,200 份。逐对核对物理包、信道、场景和无新增噪声的精确接收波形。预留的 300 个 U 包只用于诊断。WiSig 用 Main 三视图 E50，LoRa 用原生六段 E112，均只用同侧冻结权重。U 的发射机真值不参与。每侧四组训练，种子 2026123221，各 5 轮、2,280 次更新，批量 50，AdamW 从 0.00045 余弦降至 0.00002，梯度范数上限 1。

| 组 | 训练方式 |
| --- | --- |
| LDR0 至 3 | 配对波形相对误差与改动惩罚 |
| LDR4 至 7 | 额外使用冻结 PAMF。按与干净包预测是否一致区分四类，保护主路正确间隔，借用另一正确路，两路均错时追求有限改善。联合特征和序列、时域、PA 三处分支按双向替换敏感度加权对齐，梯度范数平衡 |
| LDR8 至 11 | 额外用模拟器原始噪声与无噪接收信号，监督 16 个窗口的局部噪信比和配对恢复误差差异 |
| LDR12 至 15 | 以上两种约束同时使用 |

每组固定 0.25、0.5、1、1.5 四种强度。四条共享同一组参数，独立生成七景预测，预测完成后独立连接真值。每侧已有 114 个参照及 16 条新输出，共 1,944 对比较。固定已曝光 20% 接收机测试子集，每景 WiSig 33,600 包、LoRa 6,000 包，干扰模拟叠加。禁止依据测试结果回流改参、选模或选择性重跑。

## 执行

提交 3a7b1d964bb10d4d73aa1bf14d2d2796f590bbfc，N607 GPU 0 至 7，实际空闲至少 6,144 MiB 且当前 Python 计算进程少于 2 条，每卡本轮最多一条。通过真实权重无查询梯度与推理检查后自动分片、训练、冻结、预测、评分。遇非有限值、合同不符、冲突、缺失产物或技术失败停止新派发，健康进程与既有产物保留。记录检查点、覆盖、改动幅度、预留包诊断、七景预测和配对指标。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-detail-residual-wisig-lora-m32-r132-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-detail-residual-wisig-lora-m32-r132`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-detail-residual-wisig-lora-m32-r132-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-detail-residual-wisig-lora-m32-r132-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py detail_residual > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-detail-residual-wisig-lora-m32-r132-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py detail_residual > independent.log 2>&1 < /dev/null &`。
