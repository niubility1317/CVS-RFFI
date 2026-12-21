# LCP4 保留决策的半宽修正

[矩阵与命令](experiment.json) · [状态](events.jsonl) · [源域选择依据](../20261221-phase1-lcf1-source-ablation-wisig-lora-m2-r01/report.md) · [首轮剪枝](../20261221-phase1-lcf1-pruning-wisig-lora-m8-r01/report.md)

只验证 P-half。根据同侧 300 个源 U 包和 1,800 次受扰观测，在完整保留 SRK1 与 PDV4 时，192 缩为 96 后与干净伪类一致数两侧均净增，分别为 1 和 4。该源域现象很小，须用固定面板验证。本行不追加训练，保留原版全部决策，只裁未用计算和两个条件层的一半隐藏单元。加载前沿用 R149 同侧原数据与来源核对，实际张量须等于 LCP0 基底和 LCP1 修正器。

相对 R149 原始 LCF1 要求参数减少、两侧六景准确率均严格提高、干净各损失不超过 0.25 个百分点。另报同进程原版与半宽版的 G、G 加 F 单包中位数与 P95。独立小幅剪枝不沿用首轮 30% 深剪指标，不改变首轮主行。沿用曝光的 20% 物理面板和同侧冻结 PAMF。WiSig 每景 33,600，LoRa 每景 6,000，同一行先固定干净和六种 practical 的全部预测，再由独立 CPU 评分子进程连接真值。禁止以新成绩改阈值或挑选重跑。

N607 分别用 GPU 5、4，启动前空闲显存至少 6,144 MiB 且已有 Python 计算进程少于两个，避开首轮正在预测的 GPU。代码 9b36e2634cd7cf1f8b710c1caa96f685c4eda1e1，目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261221-phase1-lcf1-half-width-wisig-lora-m2-r01-release，运行根 /home/szu2070436088/2510044040/CV-SincNet/runs/20261221-phase1-lcf1-half-width-wisig-lora-m2-r01。无查询真实检查通过后继续，若来源、状态、数值、输出或评分失败，保留现状，不改动其他任务。实际权重、计时、七景预测、逐行评分和配对区间分别保存在本侧 LCP4 目录。

## 完成记录

[已完成的结果与解释](overview.md)
