# 方向学习全矩阵三组配对复验

[配置和完整命令](experiment.json) · [运行记录](events.jsonl) · [A 组原始方法和消融](../20261218-phase1-iq-direction-student-wisig-lora-m32-r96/report.md)

## 复验目的

方向学习首组有两版在两侧均为正增益，但 LoRa 的差异很小。本轮完整复验全部八组拟合、十六种输出。不按测试排名挑选子集。A 组来自 r96，原预测直接复用。B、C 组各侧分别从头拟合方向头，模型和训练批次顺序种子 2026123102、2026123103。A 组为 2026123101。其他状态与配对固定。

| 连续输出 | 保留输出 | B / C 新行 | 训练机制 |
| --- | ---: | ---: | ---: |
| DGR0 | DGR1 | DGR0B / DGR0C 及对应保留行 | 原始 IQ |
| DGR2 | DGR3 | DGR2B / DGR2C 及对应保留行 | 原始 IQ 加重绘对比 |
| DGR4 | DGR5 | DGR4B / DGR4C 及对应保留行 | 观测坐标 |
| DGR6 | DGR7 | DGR6B / DGR6C 及对应保留行 | 观测坐标加重绘对比 |
| DGR8 | DGR9 | DGR8B / DGR8C 及对应保留行 | 低秩调制 |
| DGR10 | DGR11 | DGR10B / DGR10C 及对应保留行 | 低秩调制加重绘对比 |
| DGR12 | DGR13 | DGR12B / DGR12C 及对应保留行 | 低秩调制加全样本定向 |
| DGR14 | DGR15 | DGR14B / DGR14C 及对应保留行 | 低秩调制加全样本定向与重绘对比 |

## 训练与数据

两个数据集共用方向网络，各自使用本侧冻结 SFD5、SFD11、原始 PAMF 和 r92、r93、r96 相应的源监督缓存。每侧 1,600 个物理包，每包 24 次受扰重放和一次干净观测，每批含 24 对相同信道重绘。各拟合固定六轮、2,400 步，保持相同学习率、参数和损失。两种输出共享完全相同的模型参数，单独冻结和评分。推理仅使用当前受扰 IQ。

本轮只改变方向预测头初始化和顺序，上游恢复链保持冻结。重复结果检验新模块对优化随机性的敏感程度。每个版本同步报告干净原本判对层的误伤、找回、低郊和低城。

## 测试和区间

固定已曝光开发面板。每景 WiSig 33,600 个物理包、LoRa 6,000 个物理包，每行预测干净及六种模拟环境，全部视图固定后独立评分。训练使用同侧源 U，不读 U 和目标发射机真值。主对照为固定首组 SFD11。按两侧六景共同改善且各自干净最多降低 0.25 个百分点检查。

每侧 32 个新增输出，与 10 个历史参照、16 个原始方向版本及其他新增输出逐包比较，共 1,328 组。先在同一物理包内合并三个种子的正确性差值，再按整台接收机有放回抽样 20,000 次。双侧独立抽接收机，百分数等权。报告六景、干净、低郊、低城的三组差和区间。所有结果均为已曝光面板探索。

提交 e5f1f2b5a9b0dd3e7bed76d51d5b2dfba6956802。环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-direction-replicas-wisig-lora-m64-r97-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-direction-replicas-wisig-lora-m64-r97`，独立评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-direction-replicas-wisig-lora-m64-r97-scores`。只在 N607，0 至 7 卡，启动时至少 10,240 MiB 可用。每卡最多本任务一个训练或预测进程，计入其他作业最多两个 Python 计算进程。真实权重无查询检查后自动运行。技术失败、非有限值、合同差异、输出冲突停止新派发，保留健康任务。输出为权重、诊断、逐景预测、配对评分和三组区间。

调度命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-direction-replicas-wisig-lora-m64-r97-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py direction_replicas > controller.log 2>&1 < /dev/null &`，独立评分命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-direction-replicas-wisig-lora-m64-r97-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py direction_replicas > independent.log 2>&1 < /dev/null &`。
