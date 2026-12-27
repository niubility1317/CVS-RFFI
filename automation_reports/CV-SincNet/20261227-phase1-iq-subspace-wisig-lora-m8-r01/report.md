# 第 38 轮　用源端周期波形估计干扰

[预登记](experiment.json) · [状态记录](events.jsonl) · [四片诊断](pilot.csv) · [复算程序](pilot.py) · [功率估计来源](../20261227-phase1-iq-svdfront-wisig-lora-m8-r01/report.md)

## 问题

第 37 轮根据同一个包中各周期的相关性估计噪声。在 R148 的四个训练分片 1、5、9、13 上，用加噪前波形估计周期内部的复数协方差。其 99.9% 能量在 WiSig 需 15 个方向，在 LoRa 需 5 个方向。在另外四个分片 0、4、8、12 上每景 96 包，使用模拟器功率，LoRa 低仰角城区的相对误差由 0.904735 降到 0.014145。相同条件下单包周期矩阵收缩为 0.077055。WiSig 三者分别为 0.370094、0.143874、0.154447。此处只度量第一窗口的波形误差，功率和无噪声波形仅源端模拟可见。

检验将滤波方向从周期之间换到周期内后，能否提高接收机未见时的身份保持。借鉴 [Edfors 等对信道相关性的降秩线性估计](https://portal.research.lu.se/en/publications/ofdm-channel-estimation-by-singular-value-decomposition-2/)，本轮对受扰波形而非已知导频的信道参数估计，保留全部特征方向。用相干保护判断低能量但跨周期重复的分量是否包含有益指纹。

## 结构及对照

四台训练接收机共 3,840 个物理源 U 包，每包六景。同侧 R148 与 BTL1 配对库按物理顺序、场景和两份抽噪对齐。只使用每条加噪前信道波形一次。每包 RMS 归一，按 20 或 1024 点组成行。累积所有行的 SᴴS，按对角均值归一得到 R=U diag(λ) Uᴴ。WiSig 尾部 16 点以同样方法单独估计。复数矩累加和特征分解用双精度，部署采用 complex64。继承同侧固定的 PVS3 功率层，源端第 2,400 步冻结，权重与其他 PVS 组共享。未读取其经验增益作为模型参数。无新增梯度训练、身份标签、识别器指导或目标拟合。原 BTL1 仍有历史识别指导。

用当前包功率层得到噪声占比 v，令 t=v/max(1−v,10⁻⁵)，g(t)=λ/(λ+t)。包内的周期矩阵 X 投影为 C=XU，基线 Z=(C·g(t))Uᴴ，点乘按列进行。设 m 是完整周期数，H=ZZᴴ/max(tr(ZZᴴ),10⁻¹⁰)。保护组在 Z 上加 (HC·(g(t/m)−g(t)))Uᴴ。相同的周期重复 m 次时，公共方向的噪声按 m 分之一处理，尾段只有一行时沿用基线。最后按比例混合滤波信号与原观测，经过一次同侧 BTL1。两侧各 8,877,429 个参数，含额外复数基等在内完整状态为 9,077,337 和 13,719,477 个实数。

| 版本 | 保护相干模态 | 滤波波形比例 |
|---|---|---:|
| PWB0 | 否 | 1 |
| PWB1 | 是 | 1 |
| PWB2 | 否 | 0.5 |
| PWB3 | 是 | 0.5 |

PWB3 对 PWB2 检验相干保护，对 PWB1 检验保留原信号的作用。与 PVS1、PVS3 按相同比例比较方向变化。若纠回少于误伤则该侧失败。仅 PWB3 在两侧六景正确数分别严格高于 BTL1 的 159934 和 28442，或均达到 85%，才自动全量复测。开发面板已曝光，WiSig 2026092701 和 LoRa 2026092702 各景 33,600 和 6,000 条。所有七景预测固定后独立评分。P0 为全量 WiSig 论文 residual 跨接收机与 LoRa Full 三读出六景准确率各自至少 85%，干净与跨日期另列。

输入输出为单个原生复数 IQ，WiSig 25 MHz、256 点，LoRa 1 MHz、8192 点。分侧冻结权重、独立推理入口与成本记录随结果交付。已查 OSR R60 和 SCALR R82，各自负责联测。CMX3 全量任务保持原样。

提交 `60366ead5348ffe027fbecde58d82275917f1e8c`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-subspace-wisig-lora-m8-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261227-phase1-iq-subspace-wisig-lora-m8-r01`。28 项任务、8 行。N607 优先 4–7，可用 0–7，开集优先。实权重冒烟 WiSig 和 LoRa 预留 5900 和 8900 MiB，正式取实测预留峰值 1.3 倍加 1800 与 3900 和 5100 MiB 的较大值，再留 1536 MiB。至多两个 CPU 合并或评分进程。 FP32，TF32 关闭，先以正式批量和真实权重执行无查询冒烟。输入、协议、输出碰撞、技术失败、非有限或预测缺项时停止新派发并保留所有产物，其他工作保持原样。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-subspace-wisig-lora-m8-r01-release || exit 1; REC_NOISE_STUDY=PWB OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu noise_extrapolation_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。控制器 PID 2570245。归档对照及编译通过。已列出工作进程的同侧真实权重无查询检查均已通过，已核对启动命令、目录、父进程、物理 GPU、显存占用及日志增长。 表内为首次有进展的快照，非显存峰值。按四台源接收机的信道波形拟合协方差。开集与 SCALR 由各自的发布者执行。

| 任务 | PID | GPU | 已用 MiB | 日志字节 |
|---|---:|---:|---:|---:|
| wisig-fit-G0 | 2570727 | 2 | 448 | 865 |
| lora-fit-G0 | 2571599 | 1 | 972 | 776 |
| lora-predict-part0 | 2584423 | 1 | 1110 | 499 |
| lora-predict-part1 | 2584787 | 2 | 1084 | 517 |
| lora-predict-part2 | 2589924 | 4 | 1084 | 1049 |
| lora-predict-part4 | 2591236 | 4 | 1084 | 1093 |
| lora-predict-part6 | 2593095 | 1 | 1084 | 932 |
| lora-predict-part3 | 2593518 | 1 | 1084 | 909 |
| lora-predict-part5 | 2594378 | 5 | 1084 | 883 |

## 完成记录

N607 VERIFIED。PWB3 的开发面板受扰六景为 WiSig 79.3859%、LoRa 78.6389%，相对 BTL1 净正确数分别变化 +108、-132。未达到双侧全量复测条件。[分析](overview.md) · [交互比较](compare.html) · [配对变化](changes.csv) · [成本](cost.csv) · [主模型重载](portable_PWB3.json)
