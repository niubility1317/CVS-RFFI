# 第 34 轮　交错周期上的硬件成分保护

[矩阵和来源](experiment.json) · [执行记录](events.jsonl) · [原始偏差校正](../20261227-phase1-iq-oddprobe-wisig-lora-m8-r01/overview.md) · [前 112 版覆盖](../20261226-phase1-iq-modecouple-wisig-lora-m8-r01/coverage.md)

## 假设

功放的非线性和记忆效应会使身份成分与信道失真同时出现在幅度相关方向。参考 [Morgan 等的广义记忆多项式](https://www.nokia.com/bell-labs/publications-and-media/publications/a-generalized-memory-polynomial-model-for-digital-predistortion-of-rf-power-amplifiers/) 和[功放非线性商的指纹识别研究](https://arxiv.org/abs/2302.13724)。本轮检验仅保留一个接收包时，按周期反复出现的幅相响应是否应在校正中被保护。子空间近似不提供器件来源真值。

## 统一结构与对照

以 OPR0 的五次 BTL1 前向生成固定偏差校正 d，先去除整体复增益方向。令 u 为原恢复的单位 RMS 形式，构造 10 个复方向，包括 u 的三次和五次项，前后一点的三次项，前后一点的能量与当前 u 的乘积，当前及前后一点的共轭项，以及共轭三次项。功率裁至 5，方向去除整体复增益后按 RMS 归一，下限 0.05。

以这些方向为列构成 Φ，求解 min ‖d−Φw‖²/n+0.025‖w‖²。令全包投影 a=Φw，剩余量 b=d−a。分别仅用奇数和偶数周期拟合，再重建整包 a₁、a₂。重复度 r=clip(2Re⟨a₁,a₂⟩/(‖a₁‖²+‖a₂‖²+ε),0,1)。WiSig 每周期 20 点并保留末段，LoRa 每周期 1024 点。按同一低噪声因子 s²/(s²+0.04²) 抑制低噪声校正，位移 RMS 平滑限制在 4% 以内。s 为相对扰动强度。

| 版本 | 校正方向 |
|---|---|
| OPR0 | 原始 d，冻结结果复用 |
| HPA0 | 仅投影 a |
| HPA1 | 仅剩余项 b |
| HPA2 | b + r a，保留重复成分的校正 |
| HPA3 | b + (1−r) a，抑制重复成分的校正 |

比较 HPA3 与 HPA2 的实际纠回及误伤，并以 HPA1 检查是否需要条件门控。双侧净正确数须分别优于对应对照，才支持普遍改善。仅 HPA3 在双侧曝光面板同时严格超过 BTL1 的 159934、28442 次正确，或双侧均达到 85% 才发布全量复测。全量以 WiSig 论文 residual 跨接收机和 LoRa Full 六景三识别器均值分别达到 85% 验收。跨日和干净结果另列。每侧按 7 景分片，独立无真值 CPU 合并后评分。已查 OSR R56 与 SCALR R76，其他方向继续使用已冻结的独立版本。

## 来源、计算和权限

两侧均为 8,876,052 参数，采用原 BTL1 同侧权重和已核实的 LCF1 至 BTF23 继承链。沿用原 APS 的输入、种子和方向，历史选型有开发曝光。每侧独立冻结主干，新增两个定长向量，无新训练或阈值拟合。每侧 300 个源 U 仅作留出诊断，按 5 台接收机与 3 个冻结读出逐一检查。不读 U 身份，不以目标数据训练。实际部署只输入当前包，输出等长复数 IQ。WiSig Main 25 MHz 256 点、LoRa Full 1 MHz 8192 点。固定 20% 面板各 33,600 和 6,000 包，评测识别器分别为 2026092701 和 2026092702。每行七景预测全部固定后独立 CPU 评分，保留分场景、干净、逐设备、配对纠回误伤、时延与计算开销。

提交 `aa941e10e19749c2d7fec66166a584a03f969b16`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-hardware-wisig-lora-m8-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261227-phase1-iq-hardware-wisig-lora-m8-r01`。28 项任务、8 行。N607 4–7 first then 2,3,0,1. Shared reservations under per-card locks. OSR priority. WiSig/LoRa 5900/8900 MiB plus 1536 MiB safety. Two CPU scorers. FP32，TF32 关闭，先以正式批量和真实权重执行无查询冒烟。输入、协议、输出碰撞、技术失败、非有限或预测缺项时停止新派发并保留所有产物，其他工作保持原样。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-hardware-wisig-lora-m8-r01-release || exit 1; REC_NOISE_STUDY=HPA OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu noise_extrapolation_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。控制器 PID 2493676。归档对照及编译通过。已列出工作进程的同侧真实权重无查询检查均已通过，已核对启动命令、目录、父进程、物理 GPU、显存占用及日志增长。 表内为首次有进展的快照，非显存峰值。只用 300 个同侧源端留出包作诊断。开集与 SCALR 由各自的发布者执行。

| 任务 | PID | GPU | 已用 MiB | 日志字节 |
|---|---:|---:|---:|---:|
| wisig-fit-G0 | 2494026 | 5 | 468 | 505 |
| lora-fit-G0 | 2494013 | 4 | 1420 | 443 |
| wisig-predict-part4 | 2496235 | 1 | 868 | 478 |
| wisig-predict-part2 | 2496081 | 7 | 868 | 471 |
| lora-predict-part0 | 2503854 | 4 | 1616 | 535 |
| lora-predict-part1 | 2505259 | 2 | 1446 | 517 |
| lora-predict-part2 | 2505567 | 6 | 1446 | 514 |
| lora-predict-part3 | 2505797 | 1 | 1446 | 475 |
| lora-predict-part4 | 2519436 | 4 | 1448 | 735 |
| lora-predict-part5 | 2521311 | 6 | 1446 | 679 |
| lora-predict-part6 | 2521806 | 1 | 1446 | 679 |

## 完成记录

N607 VERIFIED。HPA3 的开发面板受扰六景为 WiSig 79.8413%、LoRa 78.4528%，相对 BTL1 净正确数分别变化 +1026、-199。未达到双侧全量复测条件。[分析](overview.md) · [交互比较](compare.html) · [配对变化](changes.csv) · [成本](cost.csv) · [主模型重载](portable_HPA3.json)

[第 20 轮以来的恢复器对照](progress.md)
