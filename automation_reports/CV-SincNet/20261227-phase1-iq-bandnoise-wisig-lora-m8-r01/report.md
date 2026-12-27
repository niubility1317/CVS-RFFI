# 第 35 轮　按信号频带分配前置降噪

[登记](experiment.json) · [事件](events.jsonl) · [BVC 的训练与信道记录](../20261224-phase1-iq-biasfront-wisig-lora-m4-r01/report.md) · [教师误差分解](../20261227-phase1-iq-channelteacher-wisig-lora-m8-r01/teacher.md)

## 动机

加噪前的同次接收波形有助于恢复 LoRa 源端干净判断。直接从观测减掉整个 BVC 噪声估计时，历史 BVC1 在两侧都出现净损失。这里区分真正需要修正的频带与噪声估计中泄漏的信号分量。参考 [Ephraim 和 Malah 的谱幅度估计研究](https://doi.org/10.1109/TASSP.1984.1164453)，按当前单包的频谱信号占比控制收缩。这里使用网络输出的功率比作为近似。

## 方法及验证

同侧 BVC1 预测噪声 n，原始 IQ 为 y。按原输入 RMS 归一，记 A 和 N 为 y−n 和 n 的正交 FFT。M 为频率轴循环均值，半宽取 max(2, floor(长度/128))。设 p=M(|A|²)，v=M(|N|²)，w=p/(p+v+1e−8)。对相干保护版本，以 N′=N−A M(NA*)/(p+1e−6) 代替 N，降低与保留信号同方向的噪声估计。频域结果乘以 w 或 1−w，逆变换并恢复原增益，乘 0.5 后从 y 减去，最终经过一次原冻结 BTL1。无新训练。

| 版本 | 频带权重 | 去除相干项 |
|---|---|---|
| BVC0 | 1 | 关，复用 |
| SNG0 | 1−w | 关 |
| SNG1 | w | 关 |
| SNG2 | 1−w | 开 |
| SNG3 | w | 开 |

SNG3 对 SNG1 评估相干保护，对 SNG2 比较信号主导与噪声主导的频带，双侧分别报告净正确、纠回、误伤和已有纠回再丢失。仅 SNG3 在双侧已曝光面板受扰六景同时超过 159934、28442 次正确或同时达到 85%，才触发全量复测。P0 以两侧各自三份 PAMF 的六景合并准确率平均达到 85% 为准。WiSig 论文 residual 主口径为跨接收机，跨日另报。LoRa 使用 Full。

## 来源及发布

BVC1 的新增去噪器以同侧 R148 的 4,800 个源 U 包、86,400 个模拟信道实例拟合 7,200 步，种子 2026122402。预先核对其 BTL1 继承链、训练数据和冻结状态，部署重载逐张量比对。全模型 9,168,576 参数。下游 PAMF 仅作源端诊断与冻结预测。保留原 BTL1 中已有的历史识别器指导，U 标签始终隐藏。300 个源 U 留出包只诊断。源端表的功率占比、噪声尺度和相对幅度均来自同一冻结前端。无目标端拟合。

WiSig 25 MHz 256 点，LoRa 1 MHz 8192 点，单包 complex64 等长输入输出。每景分别为 33,600 和 6,000 包，识别器种子 2026092701 和 2026092702。每侧七景全部固定并核对物理顺序，随后独立 CPU 评分。已查 OSR R57 与 SCALR R78，保持各线联测权限。

提交 `dc47c87c7f5f90794d79ce9114e6544e49291a38`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-bandnoise-wisig-lora-m8-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261227-phase1-iq-bandnoise-wisig-lora-m8-r01`。28 项任务、8 行。N607 4–7 first then 2,3,0,1. Shared reservations under per-card locks. OSR priority. WiSig/LoRa 5900/8900 MiB plus 1536 MiB safety. Two CPU scorers. FP32，TF32 关闭，先以正式批量和真实权重执行无查询冒烟。输入、协议、输出碰撞、技术失败、非有限或预测缺项时停止新派发并保留所有产物，其他工作保持原样。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-bandnoise-wisig-lora-m8-r01-release || exit 1; REC_NOISE_STUDY=SNG FRONT_STUDY=BVC OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu noise_extrapolation_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。控制器 PID 2514720。归档对照及编译通过。已列出工作进程的同侧真实权重无查询检查均已通过，已核对启动命令、目录、父进程、物理 GPU、显存占用及日志增长。 表内为首次有进展的快照，非显存峰值。只用 300 个同侧源端留出包作诊断。开集与 SCALR 由各自的发布者执行。

| 任务 | PID | GPU | 已用 MiB | 日志字节 |
|---|---:|---:|---:|---:|
| wisig-fit-G0 | 2515198 | 5 | 406 | 444 |
| lora-fit-G0 | 2521594 | 2 | 994 | 473 |
| lora-predict-part0 | 2529916 | 2 | 1164 | 458 |
| lora-predict-part2 | 2537897 | 4 | 1132 | 605 |
| lora-predict-part4 | 2540392 | 6 | 1132 | 1043 |
| lora-predict-part3 | 2544748 | 5 | 1132 | 1173 |
| lora-predict-part5 | 2546775 | 2 | 1132 | 981 |

## 完成记录

N607 VERIFIED。SNG3 的开发面板受扰六景为 WiSig 79.4499%、LoRa 78.4917%，相对 BTL1 净正确数分别变化 +237、-185。未达到双侧全量复测条件。[分析](overview.md) · [交互比较](compare.html) · [配对变化](changes.csv) · [成本](cost.csv) · [主模型重载](portable_SNG3.json)
