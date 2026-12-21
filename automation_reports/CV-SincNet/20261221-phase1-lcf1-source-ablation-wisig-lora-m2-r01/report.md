# LCF1 源域冻结诊断

[登记和命令](experiment.json) · [进度](events.jsonl) · [首轮压缩](../20261221-phase1-lcf1-pruning-wisig-lora-m8-r01/report.md)

只读既有 LCP0 至 LCP3 本侧末步权重。使用 WiSig R35 和 LoRa R02 的原始 300 个留出源 U 包，每台源接收机 60 包，原同包六景受扰观测和干净包。用本侧冻结 PAMF 对干净 IQ 的预测作为参考。无 TX 真值、无目标输入、无新增训练、无新模型导出。检查基底内部接口能否重构四个冻结模型的输出，真实权重检查通过后执行全量源包比较。

同次前向提取 N（配对噪声基底）、S（SRK1 后）、P（PDV4 后），各用原始 192 宽和剪后 96 宽的时域修正。固定宽度比较 P 到 S、S 到 N，固定每个基底比较全宽到半宽。另列深剪与未剪、蒸馏和身份保护的增量，共 11 组。按场景记录改判、恢复干净参考一致、丢失一致以及包均相对均方根偏差。与真实目标身份成绩分开解释。

N607 的 GPU 3 与 4 各一条，仅在空闲超过 6,144 MiB 且已有 Python 任务少于两条时启动。代码 f71531d1099d19cc47bf1bab654d43c35f7bbe3e，复用发布 f588beb414ad0f9929c2d5798083a65037fe4d89 的冻结实现。在 /home/szu2070436088/2510044040/CV-SincNet/releases/20261221-phase1-lcf1-source-ablation-wisig-lora-m2-r01-release 下执行，输出 /home/szu2070436088/2510044040/CV-SincNet/runs/20261221-phase1-lcf1-source-ablation-wisig-lora-m2-r01/<side>/attribution.json。出现来源、尺寸、数值或路径冲突立即保留错误，其他任务保持运行。

## 完成记录

[已完成的结果与解释](overview.md)
