# PDV4 决策和 LCF1 条件特征压缩预登记

[逐行配置与命令](experiment.json) · [实施记录](events.jsonl) · [上一轮 LCF1](../20261221-phase1-lcf1-pruning-wisig-lora-m8-r01/overview.md) · [R128](../20261219-phase1-iq-packet-diversity-wisig-lora-m64-r128/overview.md)

## 预设结论规则

分别检验 PDP3 对同侧 PDV4、LCD3 对同侧 LCF1。要求整网参数至少减少 20%，两侧受扰六景分别严格提高，干净各下降不超过 0.25 个百分点。单独报告速度、参数、净纠错数和未满足项。其他行定位各项贡献，评测后不更改主行，也不依据测试反馈改变训练、阈值或复测。原始权重不变。

使用已曝光的 20% 面板，WiSig Main 每景 33,600，LoRa Full 每景 6,000，同包干净与六种 practical。按侧分别汇总六景，再取等权。按接收机整组配对重采样 20,000 次。逐行先冻结七景输出，本侧全部就绪后由独立 CPU 进程按相同物理顺序连接真值。部署恢复器只接收本侧当前复 IQ 包，PAMF 骨干和默认头保持冻结。

## 实施和对照

两侧独立。复用 R128 第 2,400 步 PDV0 按 PDV4 执行及同侧 R149 LCF1 的生成器，已逐项核实内嵌基底一致。保留 SRK1 与 PDV4 的两层决策，裁去不参与输出的传感器、状态头、无效候选与频谱合成。保留可选 7 个动作和回退位置，以及仍参与跨动作计算的全部噪声特征。对最终决策的两层 192、128 和两条上下文投影的 128、128，分别按每折输入与输出权重范数乘积裁至 48、32、32、32。保留五折均值减标准差及保守回退。

决策蒸馏仅用 R123、R128 同侧源 U 的 1,200 个物理包及原固定曝光，每轮 21,600 条受扰和 600 条干净，16 轮各 150 步。每折按原接收机留一，以同一折的教师相对分值、动作分布及两个上下文输出为监督。带纠错版本另在候选和回退相对干净伪类的判断不同时，对正确方向增加权重 0.15 的损失。无 U 真值、源 V、目标指导或跨侧状态。半宽条件层在 R148 对应首轮的 1,200 个生成源 U 包上每包选定一对噪声和干净控制，共 3,600 条，以中心化岭回归拟合删去单元产生的输出残差，正则为均值对角线的 0.001 倍。两个来源各自计数，不声称物理包合计互异。

PDP0 至 PDP4 依次为固定等效路径、直接剪枝、教师蒸馏、蒸馏加纠错、原宽动作生成上下文加纠错头。LCD0 至 LCD4 分别接同编号基底，条件层为全宽、半宽、半宽拟合、半宽拟合、半宽拟合。LCD5 只在 PDP0 上接半宽拟合，LCD6、LCD7 在 PDP3 上接未拟合半宽和原始全宽，对照 LCD3。每侧只训练两套最终决策头和一套上下文对，各自独立优化。独立导出后严格加载，权重一致才共享前向。留出 U 每侧 300 包，六景只作诊断。计时为各侧同卡 FP32、TF32 关闭，交错预热 4 次再测 32 次 B1，分别报告 G 和 G+F。模块乘加不含 FFT、求解与函数式计算。

## 发布

提交 abd989ca4dd7f820de76fb1e4c3ec1df285e2074。N607 GPU 7 运行 WiSig，GPU 4 运行 LoRa，每卡一个本次进程，启动时至少空闲 7,000 MiB 且已有 Python GPU 进程少于两条。环境 /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python，发布目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261221-phase1-pdv4-lcf1-decision-distill-wisig-lora-m26-r01-release，运行根 /home/szu2070436088/2510044040/CV-SincNet/runs/20261221-phase1-pdv4-lcf1-decision-distill-wisig-lora-m26-r01，日志在运行根 logs 下。实际权重无查询检查通过即继续。若来源、动作映射、输入、非有限值、目录冲突、无法执行或评分故障，保留部分产物，不动其他任务。预期收到 26 份权重、冻结记录、七景预测和评分，以及训练轨迹、源域动作、计算开销与配对表。

```sh
mkdir /home/szu2070436088/2510044040/CV-SincNet/runs/20261221-phase1-pdv4-lcf1-decision-distill-wisig-lora-m26-r01 /home/szu2070436088/2510044040/CV-SincNet/runs/20261221-phase1-pdv4-lcf1-decision-distill-wisig-lora-m26-r01/logs && ( cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261221-phase1-pdv4-lcf1-decision-distill-wisig-lora-m26-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=7 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu pdv_distill_run.py wisig > /home/szu2070436088/2510044040/CV-SincNet/runs/20261221-phase1-pdv4-lcf1-decision-distill-wisig-lora-m26-r01/logs/wisig.log 2>&1 < /dev/null & echo $! ) && ( cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261221-phase1-pdv4-lcf1-decision-distill-wisig-lora-m26-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=4 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu pdv_distill_run.py lora > /home/szu2070436088/2510044040/CV-SincNet/runs/20261221-phase1-pdv4-lcf1-decision-distill-wisig-lora-m26-r01/logs/lora.log 2>&1 < /dev/null & echo $! )
```

## 完成记录

[实际结果与分析](overview.md)
