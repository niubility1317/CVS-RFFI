# 第 32 轮　正负扰动的奇响应与波形偏差

[登记](experiment.json) · [事件](events.jsonl) · [双方差外推](../20261226-phase1-iq-extrapolate-wisig-lora-m8-r01/overview.md) · [同信道误差分解](../20261226-phase1-iq-midpoint-wisig-lora-m8-r01/paired_noise.csv)

## 问题与预先判据

同信道重抽后，LoRa 低仰角城区的对齐波形误差中，约 62% 随噪声变化。NSE3 在开发面板提高了 WiSig 的识别率，在 LoRa 多损失 183 次判断。本轮检验当波形偏差与随机响应重叠时，主动缩小这些方向的修改是否可以减少误伤。参考 [Manor 和 Michaeli 的去噪导数研究](https://proceedings.iclr.cc/paper_files/paper/2024/file/d6adf82fa531dcb8bfa53c224ce5e466-Paper-Conference.pdf)。本轮只用有限差分近似局部敏感性，BTL1 不满足已知高斯后验均值的假设。

## 同构算法

每个物理包运行一次原 BTL1，另按原 APS 的两个固定单位复方向分别正负扰动一次。沿用谱功率下四分位估计，扰动 RMS 至多为输入的 20%。分别取正负输出半和减原输出的偶响应，以及正负输出半差的奇响应，均移去沿原输出的整体复增益。两路偶响应取均值并反向，以 33 点局部一致性加权，形成待施加的相对位移 d。所有版本保留低噪声系数 s²/(s²+0.04²)，s 为相对扰动 RMS。

按物理周期把两组奇响应归一并拼成 m 行、2P 列的 H，构造 C=HHᴴ/(2P)。协方差版本将 d 在同样的周期矩阵中左乘 (I+C/λ)⁻¹，λ 取 C 平均对角元，下限 1e−10。WiSig 周期 20 点，前后各 12 个完整周期重叠平均。LoRa 周期 1024 点，8 个周期直接处理。随后移除整体复增益。斜率保护组另移除沿 j(t−t̄)z 的实投影，t̄ 按原恢复 z 的能量加权，保留原恢复中的载波斜率。所有版本平滑限制改动 RMS 不超过 4%。

| 版本 | 斜率保护 | 奇响应滤波 |
|---|---|---|
| OPR0 | 关 | 关 |
| OPR1 | 开 | 关 |
| OPR2 | 关 | 开 |
| OPR3 | 开 | 开 |

以 OPR3 相对 OPR1 的双侧误伤和净增检验滤波作用，相对 OPR2 检验相位保护。另一对照为冻结 APS3。只有 OPR3 在双侧受扰六景均严格高于 BTL1 的 159934 和 28442 次正确，或两侧均达到 85%，才升级全量三识别器复测。全量以 WiSig 论文 residual 跨接收机与 LoRa Full 六景各自的三识别器均值达到 85% 为最终判据，跨日单列。

每侧 7 个并行场景任务共享相同冻结模型和物理范围。每侧 7 份场景文件全部完成后，独立 CPU 作业核对跨景物理顺序并合并四版预测，才允许独立评分。分片和耗时分别见 part0 至 part6、complete.json。正式预测前在 clean 分片用源包测定完整成本。已查 OSR R55 与 SCALR R75，沿用本线原冻结识别器，各自联测保持独立。

## 来源、计算和权限

两侧均为 8,876,052 参数，采用原 BTL1 同侧权重和已核实的 LCF1 至 BTF23 继承链。沿用原 APS 的输入、种子和方向，历史选型有开发曝光。每侧独立冻结主干，新增两个定长向量，无新训练或阈值拟合。每侧 300 个源 U 仅作留出诊断，按 5 台接收机与 3 个冻结读出逐一检查。不读 U 身份，不以目标数据训练。实际部署只输入当前包，输出等长复数 IQ。WiSig Main 25 MHz 256 点、LoRa Full 1 MHz 8192 点。固定 20% 面板各 33,600 和 6,000 包，评测识别器分别为 2026092701 和 2026092702。每行七景预测全部固定后独立 CPU 评分，保留分场景、干净、逐设备、配对纠回误伤、时延与计算开销。

提交 `27934054e7f5162526a57d165ed771e5b795a700`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-oddprobe-wisig-lora-m8-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261227-phase1-iq-oddprobe-wisig-lora-m8-r01`。28 项任务、8 行。N607 4–7 first then 2,3,0,1. Shared reservations under per-card locks. OSR priority. WiSig/LoRa 5900/8900 MiB plus 1536 MiB safety. Two CPU scorers. FP32，TF32 关闭，先以正式批量和真实权重执行无查询冒烟。输入、协议、输出碰撞、技术失败、非有限或预测缺项时停止新派发并保留所有产物，其他工作保持原样。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-oddprobe-wisig-lora-m8-r01-release || exit 1; REC_NOISE_STUDY=OPR OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu noise_extrapolation_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。控制器 PID 2463913。归档对照及编译通过。已列出工作进程的同侧真实权重无查询检查均已通过，已核对启动命令、目录、父进程、物理 GPU、显存占用及日志增长。 表内为首次有进展的快照，非显存峰值。只用 300 个同侧源端留出包作诊断。开集与 SCALR 由各自的发布者执行。

| 任务 | PID | GPU | 已用 MiB | 日志字节 |
|---|---:|---:|---:|---:|
| wisig-fit-G0 | 2464593 | 4 | 468 | 475 |
| lora-fit-G0 | 2464431 | 5 | 1420 | 443 |
| wisig-predict-part0 | 2468667 | 4 | 924 | 464 |
| wisig-predict-part1 | 2468680 | 6 | 870 | 473 |
| wisig-predict-part2 | 2468757 | 7 | 870 | 472 |
| wisig-predict-part3 | 2468836 | 3 | 870 | 481 |
| wisig-predict-part4 | 2468973 | 1 | 870 | 479 |
| wisig-predict-part5 | 2469050 | 3 | 870 | 478 |
| lora-predict-part0 | 2474599 | 5 | 1612 | 457 |
| lora-predict-part1 | 2474685 | 2 | 1442 | 467 |
| lora-predict-part2 | 2476479 | 3 | 1442 | 694 |
| lora-predict-part3 | 2476693 | 0 | 1442 | 695 |
| lora-predict-part4 | 2477295 | 6 | 1442 | 632 |
| lora-predict-part5 | 2478196 | 4 | 1442 | 627 |
| lora-predict-part6 | 2480531 | 1 | 1442 | 628 |

## 完成记录

N607 VERIFIED。OPR3 的开发面板受扰六景为 WiSig 79.7937%、LoRa 78.8361%，相对 BTL1 净正确数分别变化 +930、-61。未达到双侧全量复测条件。[分析](overview.md) · [交互比较](compare.html) · [配对变化](changes.csv) · [成本](cost.csv) · [主模型重载](portable_OPR3.json)

[第 20 轮以来的恢复器对照](progress.md)
