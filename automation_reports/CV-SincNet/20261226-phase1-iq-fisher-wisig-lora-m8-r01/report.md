# 第 26 轮　全类别局部二次度量与波形保护

[预登记](experiment.json) · [执行记录](events.jsonl) · [RXT0](../20261224-phase1-iq-reader-transfer-wisig-lora-m8-r01/report.md) · [第 24 轮](../20261226-phase1-iq-groupmargin-wisig-lora-m6-r01/overview.md)

## 假设与对照

第 24 轮只用干净参考与当前最强竞争类的分差求导。GMR3 相对 BTL1 在开发面板净增 21 和 3 次，WiSig 仍有 348 次误伤。检验是否因只保留一条竞争方向，漏掉其他类别的响应。沿用 RXT0 的 8 个复数方向、49 维包内统计、五折平均和 5% 平滑幅度限制，新增层 3,920 个实系数。每侧完整网络 8,879,972 参数。原 RXT0 同包结果只作参考。开发计划与 GMR3 全量复测独立。

[自然梯度与 Fisher 度量研究](https://proceedings.mlr.press/v37/grosse15.pdf)说明了 KL 局部二次近似的依据。本次将度量作用在冻结识别器的类别分数上，估计线性化响应。以末类为参考，求其余每类相对分数对 16 个波形坐标的导数。拼接包内统计形成设计矩阵 J。令 g 为干净分数减 BTL1 分数，考察残差 Jw−g。先按权重 p 去掉跨类均值，再逐类乘 √p，平方和对应 diag(p)−ppᵀ。均匀对照取 p=1/C。Fisher 版本取干净与恢复分数在温度 2 下的两组概率均值，属局部近似。四版均按干净最高置信度加权，干净控制为三倍权重零改动，另加 0.5 倍同包同信道两次独立噪声下加权残差的差分平方。沿用 RXT0 岭项。保护版本在 BTL1 与干净判断相同时增加零改动拟合项，若原始直通还错则权重翻倍。整个过程隐藏源 U 的身份。部署仅用单包观测，无识别器反传。

| 版本 | 类别度量 | 保护项 |
|---|---|---|
| FNG0 | 均匀 | 关 |
| FNG1 | Fisher | 关 |
| FNG2 | 均匀 | 开 |
| FNG3 | Fisher | 开 |

FNG3 对 FNG2 检验度量增益，对 FNG1 检验原有纠回丢失是否下降。若增加复杂度而纠回、误伤和总正确数没有改善，保留负结果。仅 FNG3 两侧受扰正确数同时严格超过 BTL1 的 159,934 和 28,442，或两侧均达 85% 时自动全量配对复测。最终验收要求 WiSig 论文 residual 跨接收机与 LoRa Full 受扰六景合并三份 PAMF 平均各 ≥85%。

## 权限与发布

复用同侧 LCF1 至 BTL1 继承链、R148 物理源 U 及原 PAMF，记录见[上一份匹配来源](../20261226-phase1-iq-groupmargin-wisig-lora-m6-r01/experiment.json)。每侧 4,800 个源 U 包、28,800 对噪声和 4,800 个原包。五折按接收机留一，每折 3,840 个物理包、49,920 个观测。WiSig 每批 5 次、LoRa 9 次独立类别梯度，跨批累加和正规方程双精度，单分片乘法 FP32 且关闭 TF32。额外 300 个 U 包检查留接收机与平均输出。既有权重保留原源接收机暴露。无真值或目标拟合，不读取源 V。每行七景全部固定后独立评分。WiSig Main 25 MHz 256 点、LoRa Full 1 MHz 8192 点，原始 complex64 等长输入输出。已曝光 20% 开发面板，主识别器为 2026092701 和 2026092702。干净与跨日另列。

提交 `b44912a7730bcf82e63e6b66765fe6b4532d0272`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase1-iq-fisher-wisig-lora-m8-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261226-phase1-iq-fisher-wisig-lora-m8-r01`。14 个任务、8 行。N607 4–7 first, all eight under shared reservations and OSR priority. Source WiSig/LoRa 5500/8400 MiB, prediction 5500/7800 MiB, safety 1536 MiB. Two CPU scorers. 首步为实权重无查询冒烟。协议或输入错误、非有限、技术失败、碰撞和缺预测时停止新派发，保留其他任务和所有已有产物。输出含权重、折统计、留出诊断、计算成本、七景预测、独立评分及逐包变化。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase1-iq-fisher-wisig-lora-m8-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu fisher_edit_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。下列已派发拟合行通过真实主干与源端 PAMF 无查询检查。控制器 PID 1320161。已确认命令、工作目录、父子关系、显存和日志增长。 归档比对及远端编译通过。发布时 SCALR R24 和 OSR R08 使用各自独立版本，REC 沿用原同侧冻结识别器。

- wisig PID 1321174，GPU 4，已用 1024 MiB，日志 439 字节。
- lora PID 1325735，GPU 4，已用 1194 MiB，日志 454 字节。

## 完成记录

N607 VERIFIED。FNG3 的开发面板受扰六景为 WiSig 78.6910%、LoRa 78.8833%，相对 BTL1 净正确数分别变化 -1293、-44。未达到双侧全量复测条件。[分析](overview.md) · [交互比较](compare.html) · [配对变化](changes.csv) · [成本](cost.csv) · [主模型重载](portable_FNG3.json)

[第 20 轮以来的恢复器对照](progress.md)
