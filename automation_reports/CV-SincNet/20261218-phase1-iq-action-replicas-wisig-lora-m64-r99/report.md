# 逐动作收益与重绘监督全矩阵复验

[详细模型、命令和输出](experiment.json) · [运行事件](events.jsonl) · [首组机制和矩阵](../20261218-phase1-iq-action-value-wisig-lora-m32-r98/report.md)

## 预登记

首组 A 复用 r98 逐包冻结评分。增加完整两组 B、C，改变收益网络的初始化和批次顺序。全部四种目标和四种动作执行规则同步复验，未按单个目标分数选择训练子集。A、B、C 种子为 2026123113、2026123114、2026123115。

| 模型组 | 损失 | 输出顺序 |
| --- | ---: | ---: |
| AVP0 至 AVP3 | 分差变化 | 全动作择优、仅正向、扣除一倍标准差、连续混合 |
| AVP4 至 AVP7 | 纠回与误伤 | 全动作择优、仅正向、扣除一倍标准差、连续混合 |
| AVP8 至 AVP11 | 联合 | 全动作择优、仅正向、扣除一倍标准差、连续混合 |
| AVP12 至 AVP15 | 联合加重绘差分 | 全动作择优、仅正向、扣除一倍标准差、连续混合 |

## 数据与方法

每侧独立使用该侧 r96 的八个 A 组固定方向头与 r98 的动作测量缓存。每侧 3,200 个新源 U 物理包，每包 24 次受扰加干净自身，含 6 对同信道重绘。五台源接收机各 640 包。每折排除一台接收机的全部收益训练记录，单折每批 80 条有效观测。六轮、4,800 步固定末步。无额外动作测量或原始输入更新。推理只用当前 IQ，同侧固定映射与恢复器。PAMF 保持冻结。

## 检验

预先固定同一 20% 已曝光测试面板。WiSig 每景 33,600 包、LoRa 每景 6,000 包。每个输出单独固定干净及受扰六景预测后再独立连接真值。与 r98 同一 26 个参照及 16 个 A 组版本比较，含 B、C 组内部配对每侧合计 1,840 组。主参照 SFD11 全程固定。先合并相同物理包的三组正确性差值，再按接收机整簇有放回抽样 20,000 次，两侧独立抽样后等权。

考察完整矩阵三组均值、两侧净增是否同向、干净回退是否保持在 0.25 个百分点以内、低郊和低城、可靠层的误伤和找回。增加收益差分的逐项配对为 AVP12 至 15 减去对应 AVP8 至 11。重复只反映收益网络的训练随机性，上游方向头、物理样本、信道和噪声均固定。

运行提交 72c5ba3021dbd6594d6a7d8caee9cf4f0b8b95d9，环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-action-replicas-wisig-lora-m64-r99-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-action-replicas-wisig-lora-m64-r99`，独立评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261218-phase1-iq-action-replicas-wisig-lora-m64-r99-scores`。N607 物理 GPU0 至 7，可用显存至少 10,240 MiB，每卡本任务最多一个计算进程，已有 Python 计算任务少于两个。技术失败、合同冲突、非有限值或输出碰撞停止新派发，保留健康任务。真实权重无查询检查后自动执行。保存权重、源诊断、逐景预测、动作统计、正式配对和三组区间。

首次单元检查沿用上一轮 2,400 步断言，与本轮 4,800 步断言冲突。仅测试文件修正提交 86f7c30442ff658ac27b4fc7b8f3198f9d0a2c3e 删除旧断言。三个测试在上述同一代码发布目录通过，正式预算和运行程序未改动。

调度命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-action-replicas-wisig-lora-m64-r99-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py action_replicas > controller.log 2>&1 < /dev/null &`，独立评分命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261218-phase1-iq-action-replicas-wisig-lora-m64-r99-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py action_replicas > independent.log 2>&1 < /dev/null &`。
