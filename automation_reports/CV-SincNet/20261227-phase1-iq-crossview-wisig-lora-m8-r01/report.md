# 第 43 轮　同包跨场景训练与单向一致性

[矩阵](experiment.json) · [状态](events.jsonl) · [配对诊断](pilot.csv) · [源端复算](pilot.py) · [RPA7](../20261224-phase1-iq-rampfield-wisig-lora-m16-r01/report.md) · [CMX3](../20261227-phase1-iq-cycleblend-wisig-lora-m8-r01/overview.md)

## 动机

同一发射包两次加噪时，两个视图可能共享错误的信道估计。在每侧全部 28,800 对源端模拟观测上，原 BTL1 有且仅有一侧保留源 PAMF 干净判断的数量，WiSig 为 1,473 对，LoRa 为 4,811 对。对第二份观测的场景编号做 1 至 5 位的循环移位，保持物理包不变，这一数量分别为 2,787 至 2,947 对和 8,391 至 9,023 对。两侧均偏离干净判断的对数，LoRa 从 3,698 降至 1,592 至 1,908。以上统计使用源 U 上的冻结判断，真实身份保持隐藏。

检验在这类不一致视图上，让配对损失只调整原先偏离干净判断的一端，能否减少已有纠回的丢失。梯度阻断参考 [Chen 和 He](https://openaccess.thecvf.com/content/CVPR2021/papers/Chen_Exploring_Simple_Siamese_Representation_Learning_CVPR_2021_paper.pdf)。本轮直接在配准后的复数输出上计算一致性。

## 训练与消融

恢复第 40 轮之前 RPA7 的原始周期均值、局部卷积、载波对齐、源端损失和初始化。原始一批为 24 对受扰、4 条干净。第一份场景 i 不变，第二份改为同一个物理包的 (i+1+(epoch+shard) mod 5) mod 6。epoch、shard 均从零开始。每片 300 个同侧源 U 包，6 种场景两套抽噪与 300 个干净对照，共 3,900 行每轮各出现一次。

G0 使用平均配对平方误差。G1 保持目标数值相同，若恰有一个原 BTL1 受扰输出仍与干净判断相符，则只在该侧的配对误差路径停止梯度。若两侧都保留或都不保留，仍使用双向梯度。其余单样本波形、干净、谱形、步长、源 PAMF 指导项对两侧均保留。以 BTL1 的冻结预测决定方向，训练中的新模型不自行改动掩码。

| 版本 | 配对梯度 | 读出 | 训练组 |
|---|---|---|---|
| XCH0 | 双向 | 直接 | G0 |
| XCH1 | 按干净判断定向 | 直接 | G1 |
| XCH2 | 双向 | 相干融合 | G0 |
| XCH3 | 按干净判断定向 | 相干融合 | G1 |

XCH0 对 RPA7、XCH2 对 CMX3 检验跨场景配对。XCH1 对 XCH0、XCH3 对 XCH2 检验梯度方向。双侧分别比较误伤、丢失既有纠回和净增。若净损或丢失既有纠回增加，单独列出。仅 XCH3 在已曝光面板受扰六景正确数同时严格高于 BTL1 的 159934 和 28442，或双侧均达 85% 时复测全量。P0 由 WiSig 论文 residual 跨接收机和 LoRa Full 六景三份冻结 PAMF 各自均值达 85% 验收，干净及跨日另列。

## 数据及成本

原同侧 R148 与 BTL1 缓存共 4,800 个 U 包、62,400 个观测。每侧主 PAMF 只提供合法源端指导，原目标与源 TX 真值均隔离于拟合。两组各以 2026122401 初始化，训练 4 轮，每轮 1,200 步，AdamW 学习率 0.00035 余弦至 0.00001，权衰减 0.001、梯度裁剪 1，身份指导前 20% 线性预热。每组只训练一次，在 4,800 步固定两种读出。另 300 个源端 U 包用于诊断。完整部署模型每侧 9,168,964 个参数，直接和融合分别执行 1 和 5 次 BTL1。推理只读原生单包 complex64，WiSig 25 MHz 256 点，LoRa 1 MHz 8192 点，输出等长。每组独立七景预测后评分。开发面板各景 33,600、6,000 个包，主读出分别为 2026092701、2026092702。已查 OSR R64 和 SCALR R86，其他方向独立联测。

提交 `8a31d08bdb8f2e75ca44f3b72163dadea686124a`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-crossview-wisig-lora-m8-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261227-phase1-iq-crossview-wisig-lora-m8-r01`。46 项任务、8 行。N607 4–7 优先，0–7 共享，开集优先。无查询检查预留 WiSig 4600、LoRa 8000 MiB。训练按实测预留峰值 1.25 倍加 1600 MiB，至少 3300 和 5900 MiB。预测按同构 CMX3 实测留量预留 2700 和 3900 MiB。另留 1536 MiB 安全余量。 FP32，TF32 关闭，先以一片源数据和真实权重执行无查询冒烟。输入、协议、输出碰撞、技术失败、非有限或预测缺项时停止新派发并保留所有产物，其他工作保持原样。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-crossview-wisig-lora-m8-r01-release || exit 1; CYCLE_STUDY=XCH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu cycle_field_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。控制器 PID 2645386。归档对照及编译通过。已列出工作进程的同侧真实权重无查询检查均已通过，已核对启动命令、目录、父进程、物理 GPU、显存占用及日志增长。 表内为首次有进展的快照，非显存峰值。分别训练两种跨场景配对方式，混合版复用同组权重。开集与 SCALR 由各自的发布者执行。

| 任务 | PID | GPU | 已用 MiB | 日志字节 |
|---|---:|---:|---:|---:|
| wisig-fit-G1 | 2646635 | 4 | 588 | 503 |
| wisig-fit-G0 | 2646654 | 5 | 588 | 503 |
| lora-fit-G1 | 2647333 | 0 | 3662 | 502 |
| lora-fit-G0 | 2648233 | 2 | 3642 | 582 |
