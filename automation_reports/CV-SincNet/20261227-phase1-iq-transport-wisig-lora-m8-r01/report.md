# 第 39 轮　载波配准后的广义线性回归与协方差输送

[矩阵](experiment.json) · [状态](events.jsonl) · [第 23 轮对照](../20261226-phase1-iq-covariance-wisig-lora-m8-r01/overview.md) · [同源复算程序](pilot.py) · [分景统计](pilot.csv)

## 为什么要保留互协方差

在原 WNR3 的 64 维复数坐标中，x 为干净源 U 的中心化投影，h 为同信道两份加噪后 BTL1 投影的中点，e=h−x。有 E‖h‖²=E‖x‖²+E‖e‖²+2Re E⟨x,e⟩。四个源端训练分片每景共 240 包，按干净投影能量归一，低仰角城区的最后一项在 WiSig 上为 −0.66286，在 LoRa 上为 −0.30981。中点能量分别为 0.67062 和 1.44791。即使两份噪声取平均，信号与误差仍显著相关。低误差与身份保持可出现分歧，见[第 37 轮](../20261227-phase1-iq-svdfront-wisig-lora-m8-r01/overview.md)。

本轮用真实配对的互协方差估计增益，检验联合实虚两部分和恢复后校准离散度，能否减少误伤。复数共轭项参考 [Picinbono 和 Chevalier](https://www.researchgate.net/publication/3315815_Widely_Linear_Estimation_with_Complex_Data)，二阶矩映射参考 [Freirich 等](https://arxiv.org/abs/2107.02555)。仅检验有限数据的正则化近似。

## 统计和推理

重用第 23 轮的物理数据及构造算法，重新计算基。四台训练接收机各 960 个物理 U 包，每包 1 个干净和六景各两份观测，组成 46,080 对干净与 BTL1 估计。第五台的 960 个物理包均排除，等距抽取其中 96 包诊断。原 BTL1 的历史指导保持。新增拟合无身份标签、识别器或目标输入，部署不访问其他包。

同侧干净源 IQ 以主方向迭代求载波参考，斜率与相位对齐两次再中心化，随机子空间种子 2026122612。将原恢复和干净包分别配准并投影到该基，得行向量 z 与 x。在观测与原恢复的 0、24 点有效重合区间取较大归一化相关模平方，以 1 减所得值，按 0.01、0.06、0.2 分四档。每档加 128 个总体样本的等效统计。

用档内均值中心化，以 C 表示共轭转置在左的协方差。令 λ 为干净方差均值的 1%，求 A=(Czz+λI)⁻¹(Czx+λI)。不约束复线性的版本使用拼接实虚部的实回归，等价于允许 z 的共轭项。输送版设 D=AᴴCzzA+λI，E=Cxx+λI，将 A 右乘 D⁻¹ᐟ²(D¹ᐟ²ED¹ᐟ²)¹ᐟ²D⁻¹ᐟ²。将预测中心移至干净均值，减原 z 后重建复数校正并旋回。去掉整体复增益方向，校正至多为原恢复 RMS 的 2%。正则化、截断及投影均会影响最终二阶矩。双侧统一计算，每个版本 8,942,100 个参数，固定状态含每侧参考、均值和复数基。

| 版本 | 共轭项 | 协方差输送 |
|---|---|---|
| WCT0 | 关 | 关 |
| WCT1 | 开 | 关 |
| WCT2 | 关 | 开 |
| WCT3 | 开 | 开 |

WCT3 对 WCT1 检验协方差输送，对 WCT2 检验共轭项。与 WNR1、WNR3 逐包对照。主方案两侧均须净纠回为正才支持普遍改善。仅 WCT3 在已曝光面板双侧六景正确数分别严格大于 BTL1 的 159934 和 28442，或同时达 85%，才复测全量。单包 complex64 输入输出，WiSig 25 MHz、256 点，LoRa 1 MHz、8192 点。以原 2026092701 和 2026092702 分别覆盖每景 33,600 和 6,000 包，七景预测后独立评分。P0 为 WiSig 论文 residual 跨接收机与 LoRa Full 三份 PAMF 受扰六景均值各达 85%，另列干净与跨日。已查 OSR R61、SCALR R83，保持其他任务独立。

提交 `d5bf1e7ce1a59435592b44ad80d43ecc948325a3`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-transport-wisig-lora-m8-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261227-phase1-iq-transport-wisig-lora-m8-r01`。28 项任务、8 行。N607 优先 4–7，可用 0–7，开集优先。实权重冒烟 WiSig 和 LoRa 预留 5300 和 11800 MiB，正式取实测预留峰值 1.3 倍加 1800 与 3900 和 5100 MiB 的较大值，再留 1536 MiB。至多两个 CPU 合并或评分进程。 FP32，TF32 关闭，先以一片源数据和真实权重执行无查询冒烟。输入、协议、输出碰撞、技术失败、非有限或预测缺项时停止新派发并保留所有产物，其他工作保持原样。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-transport-wisig-lora-m8-r01-release || exit 1; REC_COV_STUDY=WCT OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu covariance_iq_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。控制器 PID 2589422。归档对照及编译通过。已列出工作进程的同侧真实权重无查询检查均已通过，已核对启动命令、目录、父进程、物理 GPU、显存占用及日志增长。 表内为首次有进展的快照，非显存峰值。按四台源接收机成对拟合仿射坐标映射。开集与 SCALR 由各自的发布者执行。

| 任务 | PID | GPU | 已用 MiB | 日志字节 |
|---|---:|---:|---:|---:|
| wisig-fit-G0 | 2595025 | 6 | 642 | 1016 |
| wisig-predict-part3 | 2598653 | 2 | 692 | 480 |
| lora-predict-part0 | 2600554 | 0 | 1084 | 785 |
| lora-predict-part1 | 2600567 | 6 | 1024 | 833 |
| lora-predict-part2 | 2600643 | 2 | 1024 | 954 |
| lora-predict-part3 | 2600720 | 0 | 1024 | 1057 |
| lora-predict-part4 | 2600797 | 6 | 1024 | 835 |

## 完成记录

N607 VERIFIED。WCT3 的开发面板受扰六景为 WiSig 78.6151%、LoRa 74.9806%，相对 BTL1 净正确数分别变化 -1446、-1449。未达到双侧全量复测条件。[分析](overview.md) · [交互比较](compare.html) · [配对变化](changes.csv) · [成本](cost.csv) · [主模型重载](portable_WCT3.json)

[第 20 轮以来的恢复器对照](progress.md)

[第 1 至 39 轮共 144 版同包覆盖分析](coverage.md)
