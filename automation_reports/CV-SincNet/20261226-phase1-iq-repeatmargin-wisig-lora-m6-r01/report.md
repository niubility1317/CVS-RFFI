# 第 30 轮　共享竞争类与配对响应的重复性

[来源及矩阵](experiment.json) · [执行记录](events.jsonl) · [双观测分解](../20261226-phase1-iq-midpoint-wisig-lora-m8-r01/paired_noise.csv) · [原 RXT0](../20261224-phase1-iq-reader-transfer-wisig-lora-m8-r01/report.md)

## 假设与基准

在四台源接收机的 3,840 对低仰角城区包中，LoRa 有 1,168 对的两份 BTL1 恢复均偏离干净判断，其中 721 对两次指向不同类别。WiSig 对应为 373 对和 201 对。若两份噪声下求导使用不同竞争类，局部间隔的变化同时包含竞争类切换和波形差异。借鉴[慢特征分析](https://doi.org/10.1162/089976602317318938)的方向稳定性，把时间相邻替换为同信道独立抽噪，用广义特征值估计梯度方向的重复性。

固定 RXT0 为独立选竞争类、不加谱衰减的对照，复用已完成的同包预测。SJR1 在两次分数均值上选取除干净判断外的最高类。SJR2 保持各自最高竞争类，增加谱衰减。SJR3 同时采用共享竞争类和谱衰减。若 SJR3 相对 SJR1 未双侧增加正确判断，衰减的净收益假设未获支持。仅 SJR3 在双侧受扰六景分别严格超过 BTL1 的 159934/201600 和 28442/36000，或双侧均达到 85% 后进入全量复测。

## 同构算法

在 RXT0 的 8 个复方向和 49 维包内统计之积上拟合局部间隔，使用相同置信度、目标、干净零改动约束、噪声差分和岭回归，得到 w。对每折的两份噪声设计矩阵 J₁ 和 J₂，令 A=J₁ᵀJ₁+J₂ᵀJ₂，C=J₁ᵀJ₂+J₂ᵀJ₁。令 LLᵀ=A+0.04 diag(A)+0.002 NI，其中 N 为该折训练观测数。分解 L⁻¹CL⁻ᵀ=U diag(ρ) Uᵀ。把 Lᵀw 投到 U 基后乘裁至 [0,1] 的 ρ，再映回复系数坐标。部署时五折校正取均值，平滑限幅至 5% RMS；只需一次 BTL1 和 3,920 个附加系数。源端拟合不读取 TX 真值，上述统计只用训练接收机。已查 OSR R11 与 SCALR R27 记录，保持各自独立发布。

## 数据及权限

沿用同侧 LCF1 至 BTL1 的[继承记录](../20261226-phase1-iq-frameguard-wisig-lora-m8-r01/experiment.json)和 R148 源 U 的实际物理角色。两侧各 4,800 包、28,800 对受扰样本和 4,800 个干净对照。每折使用 4 台接收机的 3,840 包，同包 13 个视图保持同折。额外 300 个未参与新层拟合的 U 包分别检查平均和留出接收机结果。原识别器和主干保留其源训练历史。真值隐藏，源 V 和目标隔离于拟合。WiSig Main 25 MHz 256 点，LoRa Full 1 MHz 8192 点。结构一致，每侧 8,879,972 参数，独立权重，原生单包 complex64 等长输入输出。

固定历史曝光的 20% 开发面板，主识别器 2026092701、2026092702。先七景预测后独立评分。干净、逐场景、设备、跨日及配对转换另列。最终由 WiSig residual 跨接收机与 LoRa Full 受扰六景三识别器平均准确率分别达到 85% 验收。仅 REC 行，不替换其他方向模块。

## 发布

提交 `7818e546a69ffe39eb7ab1bbd18729bdde3a35ea`。N607 CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase1-iq-repeatmargin-wisig-lora-m6-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261226-phase1-iq-repeatmargin-wisig-lora-m6-r01`。12 项任务，6 行。N607 4–7 first then 2,3,0,1. OSR priority, shared locks and pending peak reservations, 1536 MiB safety. WiSig/LoRa source 5900/9300 MiB, prediction 5500/7800 MiB. Two CPU scorers. 真实同侧主干和源端识别器无查询检查后执行。FP32，TF32 关闭，组内矩累计及求解 FP64。输入、协议、非有限、输出碰撞、技术失败或预测缺项时停止新派发。保留权重、分组统计、留出记录、开销、预测及独立配对结果。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase1-iq-repeatmargin-wisig-lora-m6-r01-release || exit 1; REC_MARGIN_STUDY=SJR OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu group_margin_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。控制器 PID 1367772。归档对照及编译通过。已列出训练行的同侧真实权重无查询检查均已通过，已核对启动命令、目录、父进程、物理 GPU、显存占用及日志增长。 表内为首次有进展的快照，非显存峰值。每折只用四台接收机拟合新增层。开集与 SCALR 由各自的发布者执行。

| 任务 | PID | GPU | 已用 MiB | 日志字节 |
|---|---:|---:|---:|---:|
| wisig-fit-G0 | 1369183 | 7 | 1446 | 510 |
| lora-fit-G0 | 1369955 | 6 | 1382 | 454 |

## 完成记录

N607 VERIFIED。SJR3 的开发面板受扰六景为 WiSig 79.3457%、LoRa 78.9972%，相对 BTL1 净正确数分别变化 +27、-3。未达到双侧全量复测条件。[分析](overview.md) · [交互比较](compare.html) · [配对变化](changes.csv) · [成本](cost.csv) · [主模型重载](portable_SJR3.json)

[第 20 轮以来的恢复器对照](progress.md)

## 恢复记录

2026 年 12 月 27 日按用户恢复指令继续原调度器。暂停时已派发的预测在原目录完成，已核实子进程终态、预测文件和完成记录。恢复后仅补充原计划中待执行的独立评分，无重复训练和重复预测。未发现失败行。
