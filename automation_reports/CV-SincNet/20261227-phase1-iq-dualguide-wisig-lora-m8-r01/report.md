# 第 45 轮　两份冻结 PAMF 对同一恢复波形的梯度指导

[实验矩阵](experiment.json) · [状态](events.jsonl) · [RXT 的源端合同及两份指导](../20261224-phase1-iq-reader-transfer-wisig-lora-m8-r01/report.md) · [原单读出训练](../20261224-phase1-iq-rampfield-wisig-lora-m16-r01/report.md)

## 动机与对照

在同一批额外 300 个 LoRa 源 U 包的受扰六景上，CMX3 对 BTL1 的干净判断保留数，按主读出、第二份和第三份 PAMF 顺序分别变化 +7、−2、−6 次，[分组数值](../20261227-phase1-iq-cycleblend-wisig-lora-m8-r01/three_readers.csv)。PWB3 的同口径变化为 −11、+1、+17 次，[分组数值](../20261227-phase1-iq-subspace-wisig-lora-m8-r01/three_readers.csv)。不同识别器对同一修正可能反应相反。RXT 曾在小型复系数回归上使用两份指导。本轮直接训练周期修正网络，并对同一包两次求复数 IQ 梯度。

沿用同侧 RPA7 原字段、初始化和同一信道的两份独立噪声配对。WiSig 使用 2026092701、2026092702，LoRa 使用 2026092702、2026092701。按原 BTL1、R148 物理序号和两侧原生源合同核对，冻结默认分类头和全部识别器权重。使用每份 PAMF 自己对干净源包的判断、置信度和特征。第三份 2026092703 只作训练结束后的源端诊断和可能的全量复测。无 TX 真值、目标或源 V 拟合。原主体训练历史保留。

## 计算方法

每个识别器的损失为 0.035 倍温度 2 的置信度加权 KL、0.060 倍既有间隔保护和 0.12 倍干净特征余弦损失之和，继承 RPA7 原公式。分别对输出复数波形求梯度 a、b，内积取实部。G0 使用等权。G1 在每包的凸组合 b+w(a−b) 中求最小范数，w=clip(−Re⟨b,a−b⟩/‖a−b‖²,0,1)。分母不超过 10⁻²⁴ 时取一半。权重停止梯度。参考 [Sener 和 Koltun](https://proceedings.neurips.cc/paper/2018/hash/432aca3a1e345e339f35a30c8f65edce-Abstract.html) 的多目标方法，本轮在 IQ 空间求组合。完全反向时合成梯度可以为零，共享参数更新还受波形损失影响。记录两份指导的平均损失值、梯度内积为负的比例、第一份权重及合成幅度。

| 版本 | 两份指导梯度 | 推理 | 训练组 |
|---|---|---|---|
| MGD0 | 等权 | 直接修正 | G0 |
| MGD1 | 最小范数 | 直接修正 | G1 |
| MGD2 | 等权 | 相干融合 | G0 |
| MGD3 | 最小范数 | 相干融合 | G1 |

MGD0 对 RPA7、MGD2 对 CMX3 检查额外读出的效应。MGD1 对 MGD0、MGD3 对 MGD2 检查组合规则。第三份 PAMF 的额外源端保留和主读出的开发纠回、重失和误伤单列。仅 MGD3 在两侧开发受扰六景正确数同时严格超过 BTL1 的 159934 和 28442，或均达 85%，才自动复测全量。最终以全量 WiSig residual 跨接收机、LoRa Full 六景三份 PAMF 平均准确率各达 85% 判定。跨日期和干净另列。

## 成本和数据

每侧 4,800 个源 U 包、28,800 对独立噪声和 4,800 条干净，合计 62,400 条源观测。以 2026122401 初始化，AdamW 学习率 0.00035 余弦至 0.00001，权衰减 0.001，裁剪 1，指导线性预热 20%。每组 4 轮各 1,200 步，批量 24 对加 4 条干净。各组末步固定两种读出并各自自动七景预测、独立评分。两读出的部署均无 PAMF 输入，分别执行 1 次与 5 次 BTL1，共 9,168,964 个参数。单包 complex64 原长输入输出，WiSig 25 MHz、256 点，LoRa 1 MHz、8192 点。主种子开发用各侧上述第一份读出，固定已曝光 20% 面板每景 33,600 与 6,000 条。已查 OSR R65 及 SCALR R87，联测各自发布。

提交 `cad02842bdb2c9406b8756a6b02bca1fd32c78f9`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-dualguide-wisig-lora-m8-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261227-phase1-iq-dualguide-wisig-lora-m8-r01`。46 项任务、8 行。N607 4–7 优先，0–7 共享，开集优先。无查询检查预留 WiSig 4600、LoRa 8000 MiB。训练按实测预留峰值 1.25 倍加 1600 MiB，至少 3300 和 5900 MiB。预测按同构 CMX3 实测留量预留 2700 和 3900 MiB。另留 1536 MiB 安全余量。 FP32，TF32 关闭，先以一片源数据和真实权重执行无查询冒烟。输入、协议、输出碰撞、技术失败、非有限或预测缺项时停止新派发并保留所有产物，其他工作保持原样。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-iq-dualguide-wisig-lora-m8-r01-release || exit 1; CYCLE_STUDY=MGD OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu cycle_field_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。控制器 PID 2681126。归档对照及编译通过。已列出工作进程的同侧真实权重无查询检查均已通过，已核对启动命令、目录、父进程、物理 GPU、显存占用及日志增长。 表内为首次有进展的快照，非显存峰值。分别训练等权与最小范数两种指导方式，混合版复用同组权重。开集与 SCALR 由各自的发布者执行。

| 任务 | PID | GPU | 已用 MiB | 日志字节 |
|---|---:|---:|---:|---:|
| wisig-fit-G1 | 2684871 | 7 | 572 | 503 |
| wisig-fit-G0 | 2686850 | 3 | 572 | 717 |
| lora-fit-G1 | 2694139 | 7 | 3586 | 502 |
