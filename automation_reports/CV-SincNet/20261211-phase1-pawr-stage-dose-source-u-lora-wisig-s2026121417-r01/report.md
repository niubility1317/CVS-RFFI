# DURA 和实增益中间修正的有符号剂量响应

[等剂量选择头独立复验](../20261211-phase1-pawr-equal-dose-policy-lora-wisig-s2026121401-r01/report.md)表明，单一 0.3% 剂量在 WiSig 的源训练包几乎没有识别转换，在 LoRa 的学习选择中没有实际采纳供体幅度。前五名保护版的初始净收益也未复现。LoRa 剩余 900 个新源 V 留作后续独立确认。

## 预登记

同一受扰包进入本侧 DURA 和本侧实增益，保持原 IQ 动态参考。测四种幅度方向，仅接收 IQ 的幅度差、另一支输出对齐后的幅度差、另一支粗恢复相对接收 IQ 的幅度增量、另一支末段相对粗恢复的幅度增量。各方向以正反两种符号写回，并逐窗匹配接收 RMS 的 0.15%、0.3%、0.6%。同包同窗比较，验证实际写回、共用支持以及符号和剂量的交互。

每侧 720 个本域合法源 U 物理包，排除上一轮 1,200 排序、900 采纳、360 校准和历史 120 保留包。更早研究可能使用过这批 U。每个样本生成 clean 和两种 practical。冻结本侧分类器的 clean 类别和连续分类边界用于离线机制诊断，源 U 真实 TX 不读取。实验无新训练，无 V 或目标访问。阶段增量名称指已验证恢复器的可观察中间波形到末端波形的差分。所有后续实测仍需对原 DURA v1.0、正式原生实增益及定版 PAWR-Net 独立验证。[实验登记](experiment.json) · [状态](events.jsonl)

r01 stopped before launch because the Torch 2.1 tensor reduction smoke failed. r02 replaced this immutable release.
