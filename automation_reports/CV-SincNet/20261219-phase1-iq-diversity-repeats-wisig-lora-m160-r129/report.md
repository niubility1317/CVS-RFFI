# 独立物理包覆盖与动作方向的配对种子复验

[全部命令和矩阵](experiment.json) · [事件](events.jsonl) · [原 600 包方案](../20261218-phase1-iq-anchor-state-wisig-lora-m64-r127/report.md) · [1,200 包矩阵](../20261219-phase1-iq-packet-diversity-wisig-lora-m64-r128/report.md)

## 动机和范围

r128 已按单种子条件完成双侧七景，PDV2、PDV4 对 AST18 达到点估计要求，PDV10、PDV12、PDV14 对 TWP24 达到。复验全部四个训练组，并给对照追加相同种子。首组种子 2026123129 保留原冻结结果。每侧每种子五组独立训练，每组八条读出。两个新增种子共 20 个训练、160 行七景评估。

| 模板 | 训练条件 | 种子 2026123133 | 种子 2026123134 |
| --- | --- | --- | --- |
| PDV0 至 7 | 1,200 包，每包固定 18 条 | PDR0 至 7 | PDR40 至 47 |
| PDV8 至 15 | 1,200 包，每两轮轮换 36 条 | PDR8 至 15 | PDR48 至 55 |
| PDV16 至 23 | 固定 18 条加方向监督 | PDR16 至 23 | PDR56 至 63 |
| PDV24 至 31 | 轮换 36 条加方向监督 | PDR24 至 31 | PDR64 至 71 |
| AST16 至 23 | 600 包，每包 36 条 | PDR32 至 39 | PDR72 至 79 |

原组和新增组均沿用相同物理 ID、同包观测、教师与固定末步。AST 对照只用本侧 r123 源 U 测量。PDV 同时使用本侧 r128 第二条物理波形。五折按接收机隔离，两端同折。固定同侧 SRK1、SIR0、PRR8。WiSig Main 三视图 E50 和 LoRa 原生六段 E112 始终冻结。训练不读取 U 发射机真值、V 与目标，不载入原 AST 或 PDV 预测器。只改变训练头初始化和批次顺序。两侧完全独立。推理仅输入当前包受扰 IQ。

每侧每组 16 轮共 2,400 步，每批 72 对噪声观测及 4 个干净观测。AdamW 初始学习率 0.0005，余弦至 0.00001，权重衰减 0.001。总参数 27,823,465，可训练 4,718,025。四组 PDV 和 AST 控制的前四项采用同样读出。固定风险时域 PDV2 对 AST18 可直接比较物理包覆盖，PDV10 对 PDV2 比较轮换。PDV4 对 PDV2 比较原始收益和条件风险的融合。其余读出全部照原计划独立报告。

## 评估

逐组末步冻结、单包预测，预测完备后接入独立评分器。沿用已曝光 20% 实际接收机面板，每景 WiSig 33,600 个包，LoRa 6,000 个包，干净和六种模拟 practical。新增每侧 80 个输出、50 个首组或固定历史对照、7,160 组配对。合并历史相同训练种子 TWP16、TWP24、TWP31，另列 SIR1、GPR22、SWC16 等固定对照。按接收机先平均种子后配对重采样 20,000 次，两侧等权。分开列首组、后两组与三组整体。每种子和均值都查六景双侧严格提高，各自干净降低最多 0.25 个百分点。三种子不增加独立接收机或测试包数量，逐项报告低郊低城、误报漏识与分组风险。禁止按目标结果选择性追加候选或改参数。

## 执行

代码 ce4f3363e4addd793705da63b2149fa1df663db7，N607 GPU 0 至 7，启动时可用至少 6,144 MiB，已有 Python 计算进程少于 2 个，每卡本轮最多一条。编译、23 项检查及真实源库和父权重读取通过。真实权重无查询检查通过后自动训练、预测、独立评分。合同异常、非有限值、冲突或技术失败停止新派发，健康任务与原产物保持。产物包括训练历史、冻结参数、源端诊断、动作、七景预测、独立结果和三种子对照。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-diversity-repeats-wisig-lora-m160-r129-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-diversity-repeats-wisig-lora-m160-r129`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-diversity-repeats-wisig-lora-m160-r129-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-diversity-repeats-wisig-lora-m160-r129-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py diversity_repeats > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-diversity-repeats-wisig-lora-m160-r129-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py diversity_repeats > independent.log 2>&1 < /dev/null &`。
