# 冻结 LCD3 的八段计时

[预登记矩阵和命令](experiment.json) · [进度](events.jsonl) · [原运行](../20261221-phase1-pdv4-lcf1-decision-distill-wisig-lora-m26-r01/report.md)

取本侧 R0 留出源 U 的 practical_high 原始观测前 36 包，4 包预热、32 包 B1 实测。只加载已固定的同侧 LCD3 和本侧成本汇总，严格核实上游标识。真实检查通过后用当前流上的 CUDA 事件分段，统计各段时间总和占比、均值、中位数和 P95。检查加钩前后的同包输出以及可记录模块的乘加量和参数总量。无新增模型、无训练、无目标输入或评分真值。带计时事件的时间用于内部归因，同卡原模型对照见主实验。

N607 GPU 0 和 2 各一条，至少 7,000 MiB 空闲，启动前已有 Python GPU 任务少于两个。提交 48531e2eb4c2459543617520a22205a7efb795d2，目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261221-phase1-pdv4-lcf1-module-cost-wisig-lora-m2-r01-release，复用 abd989ca4dd7f820de76fb1e4c3ec1df285e2074 版本的模型和依赖。输出 /home/szu2070436088/2510044040/CV-SincNet/runs/20261221-phase1-pdv4-lcf1-module-cost-wisig-lora-m2-r01/<side>/profile.json。遇到输入、调用顺序、数值或输出路径错误立即保留故障，主任务继续。

## 完成记录

[实际结果与分析](overview.md)
