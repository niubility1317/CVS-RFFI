# 第 40 轮　只从其他周期提取同相位信息

[矩阵](experiment.json) · [发布与评分](events.jsonl) · [同预算 RPA7](../20261224-phase1-iq-rampfield-wisig-lora-m16-r01/report.md) · [相干融合 CMX3](../20261227-phase1-iq-cycleblend-wisig-lora-m8-r01/overview.md) · [单包收缩的损失](../20261227-phase1-iq-svdfront-wisig-lora-m8-r01/overview.md)

## 假设与方法

RPA7 用同相位全部周期的特征平均值，当前采样自己的噪声也沿这条路径返回。第 37 轮直接删去低能量模态又明显损害了 LoRa 身份。本轮保留原信号与局部卷积路径，只改变六个残差块的跨周期信息。参考[非局部均值](https://ieeexplore.ieee.org/abstract/document/1467423)和[非局部网络](https://openaccess.thecvf.com/content_cvpr_2018/papers/Wang_Non-Local_Neural_Networks_CVPR_2018_paper.pdf)。这里的排除限于周期汇总路径，局部特征本身仍包含当前观测。

按原 RPA7 的复相位坐标和 4 点分组，在每层的 96 维归一化特征中，对相同周期位置的其他有效向量求均值或按 softmax(4 cos(hᵢ,hⱼ)) 加权。自身及补零位置的权重均为零。WiSig 物理周期 20 点，每组后为 5 个位置，末尾 16 点按真实长度处理。LoRa 周期 1024 点，每组后为 256 个位置。六层膨胀率为 1、2、4、8、2、1。更新去除整体复增益，限制 RMS 至 BTL1 的 12%。模型共 9,168,964 个参数，除 BTL1 外的 292,912 个参数从头训练。

| 版本 | 其他周期权重 | 读出 | 训练组 |
|---|---|---|---|
| NLM0 | 等权 | 直接修正 | G0 |
| NLM1 | 相似度 | 直接修正 | G1 |
| NLM2 | 等权 | CMX3 相干融合 | G0 |
| NLM3 | 相似度 | CMX3 相干融合 | G1 |

融合版沿用原周期相干度乘积和 OPR3 的两对正负扰动，替换 RPA7 的周期修正。两种读出每包分别需要 1 和 5 次 BTL1 前向。按 NLM1 对 NLM0、NLM3 对 NLM2 检验相似度，NLM0 对 RPA7、NLM2 对 CMX3 检验去掉自身。仅 NLM3 参与全量触发。与 CMX3 的两侧净变化若有一侧非正，则跨数据集改进假设未得到支持。

## 来源与预算

同侧 R148 的 4,800 个源 U 包、28,800 对同信道独立噪声和 4,800 条干净对照。固定 BTL1 与其缓存、冻结本侧主 PAMF，使用干净包的预测和特征，不读取 U 身份或目标来拟合。主干、物理配对和源端读出先在真实权重无查询检查中核实。每侧两次独立训练，各用同一初始化及抽样种子 2026122401，4 轮各 1,200 步，每步 24 对受扰及 4 条干净样本。AdamW、权衰减 0.001，学习率 0.00035 余弦至 0.00001，梯度裁剪 1。采用 RPA7 原始载波配准波形、同信道配对、干净锚点、谱形、步幅与身份指导损失，指导权重前 20% 线性预热，末步冻结。两读出复用同一个训练状态，额外 300 个源 U 诊断独立记录。

单包原生 complex64 输入输出为 WiSig 25 MHz、256 点，LoRa 1 MHz、8192 点。开发面板已曝光。固定 2026092701 和 2026092702 的每景 33,600 和 6,000 个包。每组冻结后独立预测七景，全部固定后单独接入真值评分。NLM3 六景正确数需同时严格高于 159934 和 28442 或双侧均达 85% 才复测全量。最终验收以 WiSig 论文 residual 跨接收机与 LoRa Full 三份 PAMF 六景均值分别至少 85% 为准。干净和跨日另列。已查 OSR R61 和 SCALR R83，闭集和开集各自发布。

提交 `0bee7378914033b2d5ac9d526f5af936ae883100`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-peercycle-wisig-lora-m8-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261227-phase1-iq-peercycle-wisig-lora-m8-r01`。46 项任务、8 行。N607 4–7 优先，0–7 共享，开集优先。无查询检查预留 WiSig 4600、LoRa 8000 MiB。训练按实测预留峰值 1.25 倍加 1600 MiB，至少 3300 和 5900 MiB。预测按同构 CMX3 实测留量预留 2700 和 3900 MiB。另留 1536 MiB 安全余量。 FP32，TF32 关闭，先以一片源数据和真实权重执行无查询冒烟。输入、协议、输出碰撞、技术失败、非有限或预测缺项时停止新派发并保留所有产物，其他工作保持原样。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-peercycle-wisig-lora-m8-r01-release || exit 1; CYCLE_STUDY=NLM OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu cycle_field_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。控制器 PID 2603543。归档对照及编译通过。已列出工作进程的同侧真实权重无查询检查均已通过，已核对启动命令、目录、父进程、物理 GPU、显存占用及日志增长。 表内为首次有进展的快照，非显存峰值。分别训练两种周期特征汇总方式，混合版复用同组权重。开集与 SCALR 由各自的发布者执行。

| 任务 | PID | GPU | 已用 MiB | 日志字节 |
|---|---:|---:|---:|---:|
| wisig-fit-G1 | 2604165 | 4 | 608 | 546 |
| wisig-fit-G0 | 2604188 | 5 | 588 | 504 |
| lora-fit-G1 | 2606389 | 2 | 4604 | 502 |
| lora-fit-G0 | 2606402 | 0 | 3642 | 500 |
| wisig-predict-G1part1 | 2614273 | 1 | 916 | 473 |
| wisig-predict-G1part3 | 2614363 | 6 | 916 | 481 |
| wisig-predict-G1part4 | 2614440 | 0 | 916 | 479 |
| wisig-predict-G1part5 | 2614518 | 1 | 916 | 478 |
| wisig-predict-G0part0 | 2615589 | 5 | 952 | 464 |
| wisig-predict-G0part1 | 2615602 | 5 | 916 | 473 |
| wisig-predict-G0part2 | 2615615 | 6 | 916 | 472 |
| wisig-predict-G0part4 | 2615769 | 3 | 916 | 479 |
| wisig-predict-G0part5 | 2615849 | 2 | 916 | 478 |
| wisig-predict-G0part6 | 2616049 | 0 | 916 | 478 |
| lora-predict-G0part1 | 2633065 | 0 | 1510 | 467 |
| lora-predict-G0part2 | 2633078 | 4 | 1510 | 466 |
| lora-predict-G0part3 | 2633155 | 5 | 1510 | 475 |
| lora-predict-G0part4 | 2633232 | 6 | 1510 | 473 |
| lora-predict-G0part5 | 2633312 | 0 | 1510 | 472 |
| lora-predict-G0part6 | 2633394 | 1 | 1510 | 472 |
| lora-predict-G0part0 | 2633051 | 4 | 1508 | 498 |
| lora-predict-G1part0 | 2649232 | 2 | 1508 | 458 |
| lora-predict-G1part1 | 2649322 | 6 | 1508 | 516 |
| lora-predict-G1part2 | 2649335 | 7 | 1508 | 466 |
| lora-predict-G1part3 | 2649482 | 2 | 1508 | 533 |
| lora-predict-G1part4 | 2649559 | 3 | 1508 | 529 |

## 完成记录

N607 VERIFIED。NLM3 的开发面板受扰六景为 WiSig 79.7927%、LoRa 79.4361%，相对 BTL1 净正确数分别变化 +928、+155。达到双侧全量复测条件。[分析](overview.md) · [交互比较](compare.html) · [配对变化](changes.csv) · [成本](cost.csv) · [主模型重载](portable_NLM3.json)

[第 20 轮以来的恢复器对照](progress.md)

已按原定条件启动 [NLM3 全量三识别器复测](../20261227-phase1-nlm3-full-wisig-lora-m4-r01/report.md)。
