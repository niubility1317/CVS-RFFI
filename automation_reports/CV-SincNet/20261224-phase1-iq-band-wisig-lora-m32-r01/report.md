# 双噪声配对的复数频带残差校正

[逐行矩阵与资源](experiment.json) · [运行记录](events.jsonl) · [紧凑主体](../20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01/report.md) · [大容量主体](../20261222-phase1-btf23-factor-wisig-lora-m48-r01/report.md)

## 研究问题

在同一套单包恢复结构上，用源域同信道两次噪声的误差差分抑制对单次噪声的拟合。对恢复信号和相位对齐的观测残差进行复数岭回归，按包内归一化残差能量调节各频带响应。移除相对原输出的整体复数缩放，校正量 RMS 上限为原输出的 12%，再乘固定强度。无需推理时接入识别器、真值、信道参数或其他包。

每侧分别使用 PGT2（SBR0 至 7）和 BTL1（SBR8 至 15）。配对序号采用相同网络和超参数，各侧独立权重。每组按序考察单频带、16 频带、加能量条件、仅加双噪声、两项都加且强度分别为 1/8、1/2、1、1/4。主结果固定 SBR15，紧凑主结果固定 SBR7。与各自主体、PGT2 的净纠回分别报告。SBR7 对 2、15 对 10 隔离配对项。其他输出全列，不回流调参或更改定版。

## 来源与判据

PGT2 由 LCF1 直蒸 C0，4,800 步后 PGD0 校准。BTL1 继承 LCF1、LCD6、SFX5、DCP1、DGD0、DCR4、TCA6、ECA3、RCA5、BPD11、BTF23 的同侧来源。既有版本选择用过开发面板。本次仅作已曝光基准研发，保留原物理映射、同侧权重与历史选版说明。复用 R148 合法 U，每侧 4,800 个物理包、28,800 对噪声、4,800 条干净对照。源 V、U 真值和目标均隔离于拟合。增量为一次闭式求解，无梯度更新，保留两侧原冻结 PAMF 及默认头。

WiSig Main 每景 25,200 个跨接收机包和 8,400 个跨接收机跨日期包，LoRa Full 每景 15 台各 400 个。单识别器固定 20% 开发面板，逐行七景预测固定后独立 CPU 评分。双侧严格超过 PGT2 需受扰六景同时高于 159,189/201,600 和 28,283/36,000。较 BTL1 的门槛为 159,934、28,442。干净与逐景表现另报。主方案分别满足双侧超过 PGT2 时按固定论文全量三识别器口径复测。原开发子集有重叠，复测仍按已曝光基准报告。

## 执行

代码 `9bbd19044b54b0d87e3d005d9fad764a9d3c6767`，N607 工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261224-phase1-iq-band-wisig-lora-m32-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261224-phase1-iq-band-wisig-lora-m32-r01`。FP32，关闭 TF32，复数矩阵累计与求解用双精度。42 项任务，32 条评分。首步真实父权重无查询检查。N607, one new GPU process per card, sustained 30 s spare MiB WiSig/LoRa prepare 3200/4200, fit 3700/5200, predict 4400/6400. Up to 2 CPU scores. 技术失败、协议错误、非有限、输出冲突或预测评分不完整时停止派发，保留产物。逐行保存权重、配置、成本、预测、七景指标与纠错记录。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261224-phase1-iq-band-wisig-lora-m32-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu band_repair_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 完成记录

N607 VERIFIED。SBR15 较 PGT2 的 WiSig、LoRa 受扰净正确数变化为 +566、-241。未达到全量复测条件。详见[全部结果与对照](overview.md)。
