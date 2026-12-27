# 第 42 轮　单包估计信道与伴随残差校正

[矩阵](experiment.json) · [事件](events.jsonl) · [相干融合](../20261227-phase1-iq-cycleblend-wisig-lora-m8-r01/overview.md) · [周期内维纳前端](../20261227-phase1-iq-subspace-wisig-lora-m8-r01/overview.md) · [144 版错例覆盖](../20261227-phase1-iq-transport-wisig-lora-m8-r01/coverage.md)

## 源端依据

在四台训练接收机的 4 个分片中抽取同一批 48 个物理包，按六景分别拟合信道。拟合输入若直接取当前受扰观测，LoRa 低仰角城区中，沿伴随残差做单位步长、RMS 平滑限制 2% 的校正后，配准切空间误差上升约 1.8%。若输入换成模拟加噪前的同信道波形，误差下降约 7.7%。[诊断](pilot.csv)和[源端复算](pilot.py)另列时变信道。

进一步仅用观测，采用 PWB1 维纳前端给出加噪前估计，固定信道、0.15 步长时，LoRa 在六景的该项误差分别下降约 3.1%、6.3%、8.9%、5.7%、7.9%、6.2%。WiSig 中低仰角城区有轻微增加。该诊断在同一小批源端训练包上进行，未加相干权重和最终融合。[数值](estimated.csv)与[计算](estimated.py)只说明波形方向的可能性。

## 单包估计

参考 [Golub 和 Pereyra 的变量投影法](https://iopscience.iop.org/article/10.1088/0266-5611/19/2/201)，固定 z=BTL1(y)，u 为其单位 RMS 波形。令 v 为当前原包或 PWB1 前端估计的单位 RMS 波形。采用原 IQ 反演的 0、−1、1、23、24、25 点零延拓时延，分别取 u 和其共轭，共 12 列组成 A。以每包 N 个点求 h=(AᴴA/N+0.002 I)⁻¹ Aᴴv/N。复数系数前后两组分别为 f 和 g，残差 r=v−Ah。实内积下的伴随为逐项将 conj(f)r+g·conj(r) 反向延迟后求和。

伴随结果除以 ‖h‖²+0.05，去掉沿整体复增益和载波斜率的分量，乘 0.15 得 d。校正为 RMS(z)·w·d/√(1+(RMS(d)/0.02)²)，w 沿用 CMX3 对 z 的周期相干度乘积。两侧统一算法。w 抑制周期一致性差时对误差信道的依赖。通道估计只属于本次前向，不跨包积累。测试时没有无噪参考、标签、接收机号或场景输入。

| 版本 | 回归观测 | 添加校正的位置 |
|---|---|---|
| VPR0 | 原包 | BTL1 |
| VPR1 | PWB1 前端 | BTL1 |
| VPR2 | 原包 | CMX3 |
| VPR3 | PWB1 前端 | CMX3 |

VPR3 对 VPR2、VPR1 对 VPR0 检验降噪观测的贡献。比较 VPR3 与 CMX3 能否在两侧都增加正确数。仅 VPR3 在已有曝光的开发面板六景同时严格超过 BTL1 的 159934 与 28442，或两侧均达 85%，才触发双侧全量复测。P0 按 WiSig 论文 residual 跨接收机和 LoRa Full 三份冻结 PAMF 六景均值各自达到 85% 验收。干净和跨日另列。

## 来源与代价

固定两侧原生同构的 CMX3 和 PWB1 组件，逐张量核对同侧 BTL1。前者继承 RPA7 的 4,800 个源 U 和冻结源 PAMF 指导，后者继承 3,840 个源 U 的功率估计和周期协方差。原 U 身份始终隐藏，无新增权重训练。四版保留 9,170,341 个参数，未使用的控制分支跳过计算。每包 1 或 5 次 BTL1，另有小矩阵求解和复数运算。仅部署同侧权重，complex64 单包等长输出，WiSig 25 MHz、256 点，LoRa 1 MHz、8192 点。三读出检查 300 个额外源 U，开发用原 2026092701、2026092702 各景 33,600、6,000 个包。七景全部固定后单独评分。已查 OSR R64 与 SCALR R84，联测由各自方向发布。

提交 `bca055a59e7cea97f4402dde8b2f90f8f7c7cc71`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-projected-wisig-lora-m8-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261227-phase1-iq-projected-wisig-lora-m8-r01`。28 项任务、8 行。N607 优先 4–7，可用 0–7，开集优先。实权重冒烟 WiSig 和 LoRa 预留 5900 和 8900 MiB，正式取实测预留峰值 1.3 倍加 1800 与 3900 和 5100 MiB 的较大值，再留 1536 MiB。至多两个 CPU 合并或评分进程。 FP32，TF32 关闭，先以正式批量和真实权重执行无查询冒烟。输入、协议、输出碰撞、技术失败、非有限或预测缺项时停止新派发并保留所有产物，其他工作保持原样。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-projected-wisig-lora-m8-r01-release || exit 1; REC_NOISE_STUDY=VPR OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu noise_extrapolation_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。控制器 PID 2634869。归档对照及编译通过。已列出工作进程的同侧真实权重无查询检查均已通过，已核对启动命令、目录、父进程、物理 GPU、显存占用及日志增长。 表内为首次有进展的快照，非显存峰值。只用 300 个同侧源端留出包作诊断。开集与 SCALR 由各自的发布者执行。

| 任务 | PID | GPU | 已用 MiB | 日志字节 |
|---|---:|---:|---:|---:|
| wisig-fit-G0 | 2635395 | 4 | 478 | 444 |
| wisig-predict-part1 | 2637615 | 5 | 1020 | 473 |
| wisig-predict-part2 | 2637630 | 6 | 1020 | 472 |
| wisig-predict-part3 | 2637707 | 7 | 1020 | 481 |
| wisig-predict-part4 | 2637842 | 3 | 1020 | 479 |
| wisig-predict-part5 | 2637922 | 0 | 1020 | 477 |
| wisig-predict-part0 | 2637514 | 4 | 1024 | 463 |
| lora-fit-G0 | 2648515 | 6 | 1522 | 443 |
| lora-predict-part0 | 2658806 | 6 | 1678 | 899 |
| lora-predict-part4 | 2677840 | 6 | 1640 | 995 |
| lora-predict-part5 | 2680251 | 4 | 1640 | 1030 |

## 完成记录

N607 VERIFIED。VPR3 的开发面板受扰六景为 WiSig 79.7927%、LoRa 78.2278%，相对 BTL1 净正确数分别变化 +928、-280。未达到双侧全量复测条件。[分析](overview.md) · [交互比较](compare.html) · [配对变化](changes.csv) · [成本](cost.csv) · [主模型重载](portable_VPR3.json)
