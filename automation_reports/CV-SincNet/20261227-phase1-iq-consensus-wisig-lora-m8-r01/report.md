# 第 44 轮　两种单包修正的局部一致性

[预登记](experiment.json) · [执行记录](events.jsonl) · [CMX3](../20261227-phase1-iq-cycleblend-wisig-lora-m8-r01/overview.md) · [二次恢复诊断](../20261227-phase1-iq-fixedbias-wisig-lora-m8-r01/pilot.csv) · [WiSig 同包开发统计](../20261227-phase1-iq-fixedbias-wisig-lora-m8-r01/joint_wisig.csv)

## 动机

WiSig 的曝光开发面板中，单独正向二次修正 FPR1 与 CMX3 相对 BTL1 同时纠回 1,162 次，同时误伤 453 次。仅 FPR1 纠回 927 次，仅 FPR1 误伤 908 次。按事后分类结果形成的交集仅作机制观察。本轮检验波形层面的局部方向是否也能识别有利改动，并把同一规则用于 LoRa。第 41 轮 LoRa 仍在独立运行，本轮不使用该轮的风险表、权重或推理结果。融合受 [Buzzard 等对多个恢复算子的一致性研究](https://arxiv.org/abs/1705.08983)启发，仅执行有限步修正。

## 结构

令 y 为接收波形，z=BTL1(y)，c 为原 CMX3 的固定输出。用 Π 去掉沿 z 的整体复增益和线性载波斜率分量。按第 41 轮定义，计算 d=Π(BTL1(z)/RMS(BTL1(z))−z/RMS(z))，a=RMS(z)·d/√(1+(RMS(d)/0.02)²)，b=Π(c−z)。复用两条路径中相同的 z。总计六次 BTL1 前向，共 9,168,964 个参数。所有网络和固定向量逐项来自同侧 CMX3。原有 RPA7 源 U 4,800 包、4,800 步及冻结 PAMF 指导保持，无新增拟合，不读取源 U 身份和目标信息训练。

以居中 33 点的有效均值 M 计算 r=clip(2M(Re(a·conj(b)))/(M(|a|²+|b|²)+10⁻⁹ RMS(z)²),0,1)。选择附加步长后限制其整包 RMS 不超过 z 的 2%，再加给原 c。若两条路径方向相反，一致性读出回到 c。

| 版本 | 附加方向 | 局部加权 |
|---|---|---|
| CAG0 | a | 无 |
| CAG1 | Π(r·a) | 有 |
| CAG2 | (a+b)/2 | 无 |
| CAG3 | Π(r·(a+b)/2) | 有 |

CAG3 对 CAG2 检验局部权重，对 CAG1 检验加入融合方向。若对原 CMX3 有一侧净损，分别报告纠回减少和新增误伤。仅 CAG3 六景正确数在两侧同时严格超过固定 BTL1 的 159934、28442 或双侧均达到 85%，才复测全量。P0 以三份冻结 PAMF 的 WiSig 论文 residual 跨接收机与 LoRa Full 受扰六景准确率各自至少 85% 验收，另列干净与跨日期。全量结果只作验证。

## 数据

当前受扰包以原生 complex64 输入，WiSig 25 MHz、256 点，LoRa 1 MHz、8192 点，等长输出。每侧 300 个额外源 U 对三个读出作一致性检查。原曝光开发面板每景 33,600 和 6,000 条，主种子 2026092701 和 2026092702，七景预测固定后独立评分。OSR R64、SCALR R87 继续独立联测。

提交 `c35f86b6862d28d003627b0f90c1205450a00ad6`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-consensus-wisig-lora-m8-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261227-phase1-iq-consensus-wisig-lora-m8-r01`。28 项任务、8 行。N607 4–7 优先，0–7 共享，开集先派。参照 CMX3 同构实例的显存。初始 2800 和 4200 MiB，正式为实测峰值的 1.3 倍加 1650 MiB 与 2600 和 3800 MiB 的较大值，另留 1536 MiB。 FP32，TF32 关闭，先以正式批量和真实权重执行无查询冒烟。输入、协议、输出碰撞、技术失败、非有限或预测缺项时停止新派发并保留所有产物，其他工作保持原样。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-consensus-wisig-lora-m8-r01-release || exit 1; REC_NOISE_STUDY=CAG OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu noise_extrapolation_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。控制器 PID 2658473。归档对照及编译通过。已列出工作进程的同侧真实权重无查询检查均已通过，已核对启动命令、目录、父进程、物理 GPU、显存占用及日志增长。 表内为首次有进展的快照，非显存峰值。只用 300 个同侧源端留出包作诊断。开集与 SCALR 由各自的发布者执行。

| 任务 | PID | GPU | 已用 MiB | 日志字节 |
|---|---:|---:|---:|---:|
| wisig-fit-G0 | 2659647 | 4 | 450 | 444 |
| lora-fit-G0 | 2659624 | 0 | 1474 | 443 |
