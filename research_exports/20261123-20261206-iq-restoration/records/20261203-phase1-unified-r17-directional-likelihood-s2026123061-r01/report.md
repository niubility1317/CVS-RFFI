# 双阶段时域与实增益方向分量求解

**FAILED。** LoRa 在真实源包烟测停止。该运行的优化步数为 0，WiSig 工作进程未启动，两侧目标预测和真值读取均为 0。

原检查比较各增益头的单个共用偏置。固定同一对合法源包、种子和初始化重现时，LoRa 频谱先验的偏置梯度绝对和在 0 至约 10⁻⁶。频谱输出权重的梯度绝对和为 2.3389 和 1.4423。两个时域头、两个频谱头及两个观测头的实际输出权重梯度全部有限且非零。两段方向系数在零提案时逐包精确为 1，原生锚点输出差为 0。

保留此次终止状态。后续 r02 使用能检验频点相关输出的权重梯度进行真实源包烟测。结构、拟合种子和预算、取样范围、指标以及停止规则沿用已登记设置。

[登记](project:/automation_reports/CV-SincNet/20261203-phase1-unified-r17-directional-likelihood-s2026123061-r01/experiment.json) · [终止证据](project:/local_artifacts/20261203-phase1-unified-r17-directional-likelihood-s2026123061-r01/last-monitor.json) · [共用偏置诊断](artifact/source-gradient-diagnostic.json) · [逐输出权重诊断](project:/local_artifacts/20261203-phase1-unified-r17-directional-likelihood-s2026123061-r01/source-gradient-weights.json)
