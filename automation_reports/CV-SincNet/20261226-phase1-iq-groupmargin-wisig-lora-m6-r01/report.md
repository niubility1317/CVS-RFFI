# 第 24 轮　按源接收机与干净判断保护分组间隔

[实验矩阵](experiment.json) · [事件](events.jsonl) · [RXT0 原方法](../20261224-phase1-iq-reader-transfer-wisig-lora-m8-r01/report.md) · [第 21 轮的分设备结果](../20261226-phase1-iq-frameguard-wisig-lora-m8-r01/overview.md)

## 假设

第 21 轮 SFQ3 的 WiSig 最弱发射机多判对 1,743 次，其他设备合计却少判对 3,022 次。对新的接收机，平均源端拟合误差可能掩盖一组稳定的负迁移。本轮参考 [Sagawa 等的组分布鲁棒优化](https://arxiv.org/abs/1911.08731)，针对相对原恢复结果新增的误差调节各组权重。已有 RXT0 为同口径、同方向、同一主识别器的平均风险基准，复用其已冻结输出。

## 模型、预算与预期

RXT0 的 8 个复方向取相干残差、相邻样点、邻周期和差、两种包络调制及残差一阶差分。复增益由每包 49 个时频统计量和 5 份留接收机系数给出。使用冻结同侧 PAMF 在干净 U 上的判断、对恢复波形间隔的一阶导数、固定的 0.90 置信门槛和 0.5 倍双噪声差分损失。输入和原主干保持，输出校正 RMS 平滑限制在 5%。五折结果平均。推理无 PAMF 或跨包依赖。

GMR1 按源接收机分组，GMR2 按冻结 PAMF 在干净包上的预测类别分组，GMR3 按二者交叉分组。各组二次损失减去保持 BTL1 时的组内损失，除以整体基准损失加 0.001。对裁到 ±2 的比值乘 0.75 更新对数权重。初值为组频率，每次以原组频率和当前指数权重的均值求解，固定初始岭项。每折 6 次权重更新、7 次直接求解。原对照拟合方向与采样不变。预期 GMR3 减少 RXT0 最差接收机的损失并改善总正确数，分别报告各组正负项。仅 GMR3 在两侧受扰六景严格超过 159,934、28,442 或均达 85% 时进入完整三识别器复测。

## 数据及权限

沿用同侧 LCF1 至 BTL1 的[继承记录](../20261226-phase1-iq-frameguard-wisig-lora-m8-r01/experiment.json)和 R148 源 U 的实际物理角色。两侧各 4,800 包、28,800 对受扰样本和 4,800 个干净对照。每折使用 4 台接收机的 3,840 包，同包 13 个视图保持同折。额外 300 个未参与新层拟合的 U 包分别检查平均和留出接收机结果。原识别器和主干保留其源训练历史。真值隐藏，源 V 和目标隔离于拟合。WiSig Main 25 MHz 256 点，LoRa Full 1 MHz 8192 点。结构一致，每侧 8,879,972 参数，独立权重，原生单包 complex64 等长输入输出。

固定历史曝光的 20% 开发面板，主识别器 2026092701、2026092702。先七景预测后独立评分。干净、逐场景、设备、跨日及配对转换另列。最终由 WiSig residual 跨接收机与 LoRa Full 受扰六景三识别器平均准确率分别达到 85% 验收。仅 REC 行，不替换其他方向模块。

## 发布

提交 `feedc75e5c51ab4f22d78dc507235ddecdb428bf`。N607 CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase1-iq-groupmargin-wisig-lora-m6-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261226-phase1-iq-groupmargin-wisig-lora-m6-r01`。12 项任务，6 行。N607 4–7 first then 2,3,0,1. OSR priority, shared locks and pending peak reservations, 1536 MiB safety. WiSig/LoRa source 5900/9300 MiB, prediction 5500/7800 MiB. Two CPU scorers. 真实同侧主干和源端识别器无查询检查后执行。FP32，TF32 关闭，组内矩累计及求解 FP64。输入、协议、非有限、输出碰撞、技术失败或预测缺项时停止新派发。保留权重、分组统计、留出记录、开销、预测及独立配对结果。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase1-iq-groupmargin-wisig-lora-m6-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu group_margin_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。两侧已完成真实主干、源端 PAMF 无查询冒烟。控制器 PID 1283987。确认命令、工作目录、父子关系、显存和日志增长。 归档比对及远端编译通过。发布时 SCALR C0 R21 和 OSR R05 使用各自独立版本，REC 沿用原同侧冻结识别器。

- wisig PID 1284375，GPU 5，已用 1104 MiB，日志 677 字节。
- lora PID 1284920，GPU 4，已用 1048 MiB，日志 438 字节。

## 完成记录

N607 VERIFIED。GMR3 的开发面板受扰六景为 WiSig 79.3428%、LoRa 79.0139%，相对 BTL1 净正确数分别变化 +21、+3。达到双侧全量复测条件。[分析](overview.md) · [交互比较](compare.html) · [配对变化](changes.csv) · [成本](cost.csv) · [主模型重载](portable_GMR3.json)

[第 20 轮以来的恢复器对照](progress.md)

已按原定条件启动 [GMR3 全量三识别器复测](../20261226-phase1-gmr3-full-wisig-lora-m4-r01/report.md)。
