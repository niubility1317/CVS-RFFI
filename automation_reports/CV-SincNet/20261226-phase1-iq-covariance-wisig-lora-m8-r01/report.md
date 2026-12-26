# 第 23 轮　同包噪声差分与条件维纳校正

[实验矩阵](experiment.json) · [事件](events.jsonl) · [源端相位诊断](../20261226-phase1-iq-frameguard-wisig-lora-m8-r01/report.md) · [第 22 轮](../20261226-phase1-iq-framephase-wisig-lora-m6-r01/report.md)

## 问题和可证伪预测

第 21 轮出现波形误差下降但识别受损的情况。拟检验仅压低重新采噪时会改变的成分，能否减少对稳定指纹的损伤。参考 [Bhamre 等的协方差维纳滤波](https://www.sciencedirect.com/science/article/pii/S104784771630082X)，本轮将干净先验与噪声协方差分开估计。指纹观测中的载波相位、时延和非线性恢复偏差与该图像模型不同，实测纠回、误伤和低仰角城区结果分列。

## 同构单包模型

用同侧干净 U 包估计未中心化首模态，迭代两次载波与相位对齐后取均值。中心化后经随机子空间迭代和厄米特特征分解得到 64 个正交复方向 B。记在该坐标中，干净投影的协方差为 S，BTL1 输出投影为 h。总误差二阶矩取恢复与干净投影之差的外积均值。配对噪声二阶矩取同包同信道两份恢复投影之差的外积均值除以 2。后者估计给定物理包和信道时随机噪声引起的变化，保留稳定偏差的风险另计。

每包的观测与恢复在 0、24 点偏移有效区的归一化相关幅度平方取最大，以 1 减该值，用固定分点 0.01、0.06、0.2 分四档。分档矩 R 向总体收缩 128 个观测。令 λ 为 S 对角均值的 1%，解 (S+R+λI)W=R。在行向量约定下减去 hWBᴴ，旋回原相位，去掉整体复增益方向，改动量至多为恢复信号 RMS 的 2%。每条 IQ 自行估计相对斜率并旋回，无查询间统计。模型输出等长原生单包 IQ。训练拟合的额外权重为 32,768 个实数，另有两条长度 N 的复数参考及 N×64 复数基，完整实数状态按侧报告。

| 版本 | 估计对象 | 是否按包内残差分档 |
|---|---|---|
| WNR0 | 总误差 | 否 |
| WNR1 | 总误差 | 是 |
| WNR2 | 配对噪声 | 否 |
| WNR3 | 配对噪声 | 是 |

若 WNR3 相对 WNR1 未减少对已有纠回的损伤，或相对 WNR2 未增加净正确数，则对应机制在该侧缺少支持。仅 WNR3 在两侧受扰正确数严格高于 BTL1 的 159,934、28,442，或两侧均达 85% 时进入全量三识别器复测。所有版本独立报告，开发面板历史曝光保留。

## 数据、成本与执行

本次维纳估计不读取身份或使用 F 拟合，继承 BTL1 历史识别器指导。沿用[完整来源](../20261226-phase1-iq-frameguard-wisig-lora-m8-r01/experiment.json)所列同侧 LCF1 至 BTL1 及 R148 缓存、PGT2 和原 PAMF。WiSig Main 25 MHz 256 点、LoRa Full 1 MHz 8192 点。按物理包留出第 5 台源接收机，仅 4 台参与新估计。每侧 3,840 个 U 包、23,040 对噪声。首模态和协方差共用，四种解各自保存，新增梯度步为零。用留出接收机每片 6 包共 96 包作诊断，历史主干及 PAMF 仍有五台源接收机训练史。无 U 真值、V、目标支持或查询拟合。固定 20% 面板两侧主种子 2026092701、2026092702，先完成七景预测，再独立 CPU 评分。最终按 WiSig residual 跨接收机与 LoRa Full 六景各自三份 PAMF 平均 ≥85% 验收，干净和 WiSig 跨日另列。

代码 `54062cb71881f79d1d36e0350162b697fa71e8ec`，CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase1-iq-covariance-wisig-lora-m8-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261226-phase1-iq-covariance-wisig-lora-m8-r01`。14 项任务、8 行。N607 4–7 first, then 2,3,0,1. Priority OSR. Shared GPU locks, reserve pending peak gaps and 1536 MiB safety. WiSig/LoRa source 5300/11800 MiB, predict 5500/7800 MiB. Two CPU scorers. 真实主干与一个源分片无查询冒烟后正式拟合。FP32、TF32 关闭，噪声矩跨批累加与求解采用复双精度。协议、输入、非有限、输出冲突、技术失败及缺预测时停止派发，保留其他进程和已有产物。每侧独立权重、估计矩统计、诊断、时延、预测、独立评分与配对改判均保存。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase1-iq-covariance-wisig-lora-m8-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu covariance_iq_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。两侧真实主干无查询冒烟已通过，控制器 PID 1267850。已核对工作目录、参数、物理 GPU 与日志增长。 WiSig 拟合 PID 1268100，物理 GPU 6，已核实全部 16 片、46,080 个受扰观测。归档比对及远端编译通过。发布时 OSR R04 运行在 GPU 0、1，SCALR R19 已完成。REC 只评估冻结 PAMF，保留原有联合评测分工。LoRa 已先按可用容量完成无查询检查。

## CPU 推理修正

本机两线程执行复数批量矩阵乘法时，合成输入的第二条波形与单包计算偶发差异。独立重放把差异定位在 hW，投影、相位和主干输出保持一致。修复前两包回归用例有 256/512 个点超差。CPU 加载入口现逐坐标求和，修正提交 `0461c3f8b84c58cfc625be60a52819dc709a9956`。两包和十二包逐条回归通过。四个模型由原权重重新打包，双侧 8 份状态严格重载通过，并逐条比对批量中的两个包。仅交付带 `-cpu2.zip` 后缀的包，原本地排查产物保留。N607 原 GPU 路径保持不变，未重训或重测。

[冻结对照与 Phase2 交接](handoff.md)

## 完成记录

N607 VERIFIED。WNR3 的开发面板受扰六景为 WiSig 79.1701%、LoRa 78.0278%，相对 BTL1 净正确数分别变化 -327、-352。未达到双侧全量复测条件。[分析](overview.md) · [交互比较](compare.html) · [配对变化](changes.csv) · [成本](cost.csv) · [主模型重载](portable_WNR3.json)

[第 20 轮以来的恢复器对照](progress.md)
