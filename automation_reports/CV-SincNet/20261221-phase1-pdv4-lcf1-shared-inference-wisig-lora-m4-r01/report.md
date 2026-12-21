# 冻结 PDP3 和 LCD3 的执行路径优化

[步骤和矩阵](experiment.json) · [状态](events.jsonl) · [运行成本依据](../20261221-phase1-pdv4-lcf1-module-cost-wisig-lora-m2-r01/report.md)

严格加载同侧已固定的 PDP3、LCD3，不改变权重和精度。八个频谱编辑器共用原有归一化频谱坐标和输入特征，保留各自不同的网络。WiSig 使用复数实虚部重排的精确逆排列，LoRa 把同一包复制六次，独立计算六个方向的反向投影，合为一次求导。PDS3 和 LCS3 分别对应两个压缩版本。

本侧 R0 留出源 U 前 36 包用于无查询检查与计时，同进程交错测量 PDV4、LCF1、PDP3、LCD3、PDS3、LCS3 各 4 次预热和 32 次 B1。以中位时延和 P95 为准。判定执行路径能否保持原分类结果要求七景两侧全体分类编号不变，如有差异则列改判和准确率变化。完整 20% 开发面板，WiSig 每景 33,600 包、LoRa 6,000 包。本侧全部预测固定后独立 CPU 评分，对比 R128 PDV4 和 R149 LCF1。两轮就绪后再只读逐条比较同权重前后预测。

N607 GPU 1、7，至少 7,000 MiB 空闲且已有 Python 进程少于两个，本次每卡一条。提交 80cc4e34842b97c3a0c47abdf4d10936bcbce095。发布目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261221-phase1-pdv4-lcf1-shared-inference-wisig-lora-m4-r01-release，运行目录 /home/szu2070436088/2510044040/CV-SincNet/runs/20261221-phase1-pdv4-lcf1-shared-inference-wisig-lora-m4-r01。真实权重检查通过后立即进入测试，来源或输入不符、数值错误、输出冲突或执行和评分失败均保留当前产物，其他任务不变。复用主实验权重，保存路径记录、逐行预测、独立评分与成本表。

## 完成记录

[实际结果与分析](overview.md)
