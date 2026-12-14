# KRI 单源 PAMF Hybrid

状态为训练完成，冻结检查点已用于[联合评测](../20261214-phase1-pawr-v18-crosschannel-s2026122450-r01/report.md)。N607 GPU 7，PID 2211542。代码 5ee0c522169557a544844266421719fe5e9372ab。运行记录和模型保存在 /home/szu2070436088/2510044040/CV-SincNet/runs/20261214-phase1-pawr-kri-hybrid-s2026122443-r02/kri，文件为 job.log、hybrid.json 和 hybrid.pt。

16 类三视图 SIG-TIME，234,593 个参数。原 6 类网络只用合成输入检查加载，随后丢弃。训练从随机初始化开始，默认头一起训练。源域为 8 ft run1 的前导，L 共 2,240 帧，隐藏身份的 U 共 20,160 帧，另有 V 共 9,600 帧未参与训练。源内时间段用于配对。单接收机、单次采集的约束下，用三个时段替代跨日分组。按 [ORACLE 发布说明](https://www.genesys-lab.org/oracle) 读取 complex128。5 MS/s 采集，前导按 5/4 插值到 6.25 MS/s，保留 256 点。源物理起点最小间隔为 2,824 点。

Hybrid 采用原 fusion_branch 的融合与分支对比机制，数据适配实现见 [hybrid.py](../../../experiments/pawr_v18/hybrid.py)。每轮 79 次更新，前 20 轮只用 L，后 30 轮联合 L 与 U，共 3,950 步。U 曝光 606,720 次，313,602 次通过 0.95 置信度筛选，74 次采纳物理增强。曝光次数包含同一帧跨轮重复。这是针对单次采集的适配实验。

在 11 个距离的 run2 分别测试，每个距离每发射机固定 256 帧。clean 直通在 8 ft 为 2,745/4,096，在全距离为 5,752/45,056。其余视图见联合评测。

[预登记、运行命令及资源](experiment.json) · [状态记录](events.jsonl)
