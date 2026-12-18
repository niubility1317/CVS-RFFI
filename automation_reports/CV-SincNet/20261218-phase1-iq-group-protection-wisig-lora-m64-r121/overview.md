# LoRa 启动检查失败

WiSig 通过真实权重无查询检查。LoRa 组在真实源包完成一次拟合检查后，冻结 PAMF 的 sinc 滤波器读取版本计数时抛出 `RuntimeError: Inference tensors do not track version counter.`。这是启动检查的作用域错误。训练、测试预测和评分均为零行。调度和评分进程均已退出。

修正时将冻结 PAMF 评测移出恢复器的推理模式，保留评测自身的无梯度设置。矩阵、权重、数据及种子保持。原输出根保留，[新运行 r122](../20261218-phase1-iq-group-protection-wisig-lora-m64-r122/report.md) 独立执行。[原预登记](report.md)
