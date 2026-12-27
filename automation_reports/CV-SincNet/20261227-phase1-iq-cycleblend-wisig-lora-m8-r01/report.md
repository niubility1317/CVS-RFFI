# 第 36 轮　单包周期一致性与两种恢复估计融合

[来源及矩阵](experiment.json) · [事件](events.jsonl) · [RPA 的周期残差](../20261224-phase1-iq-rampfield-wisig-lora-m16-r01/report.md) · [OPR 的噪声响应](../20261227-phase1-iq-oddprobe-wisig-lora-m8-r01/overview.md)

## 科学问题

低仰角城区的原始同信道波形中，WiSig 源端干净包的首周期分量能量约占 73%，LoRa 约占 99.86%。第 27 轮的这项[诊断](../20261226-phase1-iq-folded-wisig-lora-m8-r01/spectrum.csv)表明，周期稳定性在两侧差异很大。检验当一个包内不同周期都高度相关时，应否更倚重周期场；反之更多采用基于不确定性的偏差校正。模型组合参考 [Jacobs 等的专家混合](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf)，此处只用解析的相干度，不拟合门控，不按数据集名称选择分支。

## 结构、消融和失败判据

先用单包 y 得到原 BTL1 输出 z 及内部波形，RPA7 预测相对 z 的完整周期位移 d，位移 RMS 不超过原输出的 12%。OPR3 复用 z，再计算两组正负扰动所得的四个波形，用奇响应协方差滤波、载波斜率保护及低噪声保护得到波形 v。两种计算在每个包上都执行。使用 z 中的 m 个完整周期，周期长度 P 按物理协议取 20 和 1024。对任意两个周期的公共复增益不敏感，取内积模平方除以两段总能量的乘积，得到 cᵢⱼ。每周期先对其他周期的相干度求均值，再将 m 个均值相乘得到 w。该值用于加权，不作为概率报告。WiSig 剩余 16 个采样点只在计算 w 时排除，输出仍保留全部 256 点，LoRa 保留全部 8192 点。

输出为 z+w α d+(1−w)(v−z)。不设基于目标数据的阈值，原始两个分支始终固定。

| 版本 | w | α |
|---|---|---:|
| CMX0 | 0.5 | 0.5 |
| CMX1 | 逐包 | 0.5 |
| CMX2 | 0.5 | 1 |
| CMX3 | 逐包 | 1 |

CMX3 对 CMX2 检验相干度，对 CMX1 检验全幅周期校正。若某侧未改善，分开列出误伤和纠回。冻结的 RPA7、OPR3 各自为历史研究中的预指定完整机制。开发面板曾曝光，继承方法的比较仅作该面板上的研发证据。仅预指定 CMX3 同时严格超过 BTL1 的 159934、28442 次正确，或两侧均达到 85%，才自动全量复测。按 WiSig residual 跨接收机和 LoRa Full 的三识别器六景各自平均准确率达到 85% 验收。干净、跨日、各设备、各场景和逐包改判单列。

## 来源、测量和执行

继承 RPA7 的 4,800 步训练、4,800 个源 U 物理包和 62,400 条源端观测。其训练有源端冻结 PAMF 指导。所有 U 标签隐藏，未读目标数据优化模型。启动前同侧两版主干权重逐张量相同，三包批量和逐包 CPU 输出通过检查。无新拟合，单侧 9,168,964 参数，状态为 WiSig 37,474,192 字节、LoRa 47,829,136 字节。原生 complex64 单包，WiSig 25 MHz，LoRa 1 MHz。仅需本侧权重。每侧 300 个留出源 U 包对三份冻结识别器做诊断，额外记录周期权重及周期场相对幅度。

沿用固定 20% 曝光面板，单景 WiSig 33,600 条和 LoRa 6,000 条，分别使用 2026092701 和 2026092702。每侧全部分景产物完成后按物理顺序合并，才进入独立评分。第 32 和 34 轮相近成批扰动任务的实测进程显存约为 0.9 和 1.6 GiB，本轮按实际新增周期网络冒烟峰值调整预估。已查 OSR R58 与 SCALR R80，保留其他方向既有任务。

提交 `08cb9f64c2fc6899767f5c02a02a9030f0bbece9`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-cycleblend-wisig-lora-m8-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261227-phase1-iq-cycleblend-wisig-lora-m8-r01`。28 项任务、8 行。N607 4–7 优先，按剩余显存使用 0–7，OSR 优先。每卡共享锁。WiSig/LoRa 冒烟 5900/8900 MiB。按冒烟预留显存峰值的 1.3 倍加 1800 MiB 与 3900/5100 MiB 中的较大值派发，另留 1536 MiB。两个 CPU 评分进程上限。 FP32，TF32 关闭，先以正式批量和真实权重执行无查询冒烟。输入、协议、输出碰撞、技术失败、非有限或预测缺项时停止新派发并保留所有产物，其他工作保持原样。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-cycleblend-wisig-lora-m8-r01-release || exit 1; REC_NOISE_STUDY=CMX CYCLE_STUDY=RPA OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu noise_extrapolation_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。控制器 PID 2526343。归档对照及编译通过。已列出工作进程的同侧真实权重无查询检查均已通过，已核对启动命令、目录、父进程、物理 GPU、显存占用及日志增长。 表内为首次有进展的快照，非显存峰值。只用 300 个同侧源端留出包作诊断。开集与 SCALR 由各自的发布者执行。

| 任务 | PID | GPU | 已用 MiB | 日志字节 |
|---|---:|---:|---:|---:|
| wisig-fit-G0 | 2527583 | 5 | 448 | 505 |
| lora-fit-G0 | 2530595 | 0 | 1464 | 473 |
| wisig-predict-part1 | 2529150 | 5 | 988 | 471 |
| wisig-predict-part4 | 2529317 | 2 | 988 | 478 |
| wisig-predict-part2 | 2529163 | 6 | 988 | 472 |
| wisig-predict-part3 | 2529240 | 7 | 988 | 481 |
| wisig-predict-part5 | 2529395 | 3 | 988 | 478 |
| wisig-predict-part6 | 2529541 | 1 | 988 | 478 |
| wisig-predict-part0 | 2529135 | 4 | 1022 | 464 |
| lora-predict-part0 | 2539988 | 6 | 1600 | 458 |
| lora-predict-part1 | 2540003 | 4 | 1600 | 516 |
| lora-predict-part2 | 2540146 | 0 | 1600 | 560 |
| lora-predict-part3 | 2540854 | 3 | 1600 | 586 |
| lora-predict-part4 | 2542077 | 0 | 1600 | 473 |
| lora-predict-part5 | 2542557 | 7 | 1600 | 526 |
| lora-predict-part6 | 2544517 | 7 | 1600 | 783 |

## 完成记录

N607 VERIFIED。CMX3 的开发面板受扰六景为 WiSig 79.7932%、LoRa 79.3472%，相对 BTL1 净正确数分别变化 +929、+123。达到双侧全量复测条件。[分析](overview.md) · [交互比较](compare.html) · [配对变化](changes.csv) · [成本](cost.csv) · [主模型重载](portable_CMX3.json)

已按原定条件启动 [CMX3 全量三识别器复测](../20261227-phase1-cmx3-full-wisig-lora-m4-r01/report.md)。

[第 20 轮以来的恢复器对照](progress.md)
