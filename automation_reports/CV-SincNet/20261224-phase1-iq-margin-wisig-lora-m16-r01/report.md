# 冻结 PAMF 指导的恢复增益

[固定矩阵](experiment.json) · [状态变化](events.jsonl) · [原主体](../20261222-phase1-btf23-factor-wisig-lora-m48-r01/report.md) · [源缓存](../20261222-phase1-btl1-residual-wisig-lora-m48-r01/report.md)

## 方法

同侧 BTL1 固定，取观测至主干、主干至共享编辑、共享编辑至最终输出三个复数增量。去除相对输出的共同幅度和相位方向，每个方向的 RMS 限于原输出的 2%。源端以本侧冻结 PAMF 在原包上的软预测定伪身份，对同一身份与最大竞争类别的分数间隔求 IQ 梯度，投影到这些方向。原包置信度至少 0.90 时拟合有限的间隔修正，低置信度只保护原输出，干净样本目标为零，权重为 3。岭回归求解，增益经过双曲正切限幅，最终变化量 RMS 不超过 1.5%。推理使用本包能量和方向相关性，只需当前 IQ。

MGC0 至 7 的编号由三个二值项确定。加 4 表示加入 90° 正交方向，加 2 表示用十维包内统计替代常数，加 1 表示在原损失上增加 0.5 倍同包同信道两次噪声的线性化误差差分。主方案 MGC7 含 60 个新系数，与 MGC6 隔离差分项，MGC5 隔离逐包条件，MGC3 隔离正交方向。八版全部评分。原 BTL1 和 PGT2 作为冻结同包对照。

## 来源、指标和执行

复用同侧 BTL1 已登记的逐包监督，历经 LCF1、LCD6、SFX5、DCR4、ECA3、RCA5、BPD11、BTF23 的训练与剪枝祖先详见原报告和登记。使用同一 R148 的 4,800 个源 U 物理包，16 个分片，28,800 对独立噪声加 4,800 个原包。比对分片顺序、同侧来源和真实前向。无 U 真值、源 V 或目标拟合。两侧独立权重。历史选型使用过开发面板，仅报告已曝光基准表现。首轮 SBR 权重和中间状态未参与本轮。

WiSig Main 每景 33,600 包，LoRa Full 每景 6,000 包。固定五分之一面板，干净和六种 practical 全冻结后独立评分。MGC7 双侧受扰正确数都严格超过 PGT2（159,189 和 28,283）才进入原论文全量三识别器复测。另对 BTL1（159,934 和 28,442）分析校正层贡献。干净、各景、接收机、日期与发射机分别统计。不得按结果改选其他版本。

提交 `d6fe590b643ba920f6493d81b19289047be24717`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261224-phase1-iq-margin-wisig-lora-m16-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261224-phase1-iq-margin-wisig-lora-m16-r01`。FP32，TF32 关闭，岭回归使用双精度。N607 普通账户，22 项任务，16 行。首步真实权重、无查询冒烟。N607, one new GPU process per card, sustained 30 s spare MiB WiSig/LoRa prepare 3200/4200, fit 3700/5200, predict 4400/6400. Up to 2 CPU scores. 技术错误、输出冲突、输入不符或缺少合法预测时停止新派发，保留产物和其他任务。逐行记录权重、开销、七景预测、独立评分与同包变化。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261224-phase1-iq-margin-wisig-lora-m16-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu margin_gain_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 完成记录

N607 VERIFIED。MGC7 较 PGT2 的 WiSig、LoRa 受扰净正确数变化为 +763、+148。达到全量复测条件。详见[全部结果与对照](overview.md)。
