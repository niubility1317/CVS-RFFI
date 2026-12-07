# LoRa STAR B 单种子 PL 0.95 低显存执行

- run_id：`20261206-phase1-lora-star-b-full8192-pl095-s2026092702-r03`
- group_id：`phase1-lora-comparison-pl095`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（冻结预测与独立评分已完成）

## 目的与对照

保持原 STAR B 训练机制、批量与 0.95 阈值，以分段重计算和保存张量 CPU 缓存降低显存，直接在 N607 启动。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

已完成结果见下方“2026-12-07 完成与独立评分”。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 发布前核验

- PL 0.95；同一源、目标划分和原 STAR B 双置信度、教师、EMA、损失及 L16/U32 批量。
- 分段重计算与保存张量 CPU 缓存为执行优化；完整长度双视图输出和 BN 状态完全一致，梯度最大绝对差 8.06e-8。
- 真实源数据全批次训练、PL 接受分支及 checkpoint 往返通过；GPU 峰值分配 5079083008 bytes，峰值保留 7577010176 bytes。
- 测试集与原注册一致，冻结预测后自动独立评分；正式训练前执行真实源 smoke。

## 运行状态更新（2026-12-06）

N607 GPU0 实际训练 PID 4174426；真实源 L16/U32 完整批次 GPU smoke 通过，峰值分配 5076985856 字节；训练 resolved config 确认 0.95、分段重计算及保存张量 CPU 缓存。冻结后自动独立评分。

## 2026-12-07 完成与独立评分

LoRa 数据划分为 lora_rx5_main_v1:392005，输入为 2×8192 IQ，种子 2026092702。STAR B 的置信度阈值 0.95，保留源端星地增强；共完成 100 轮训练，第 76 至 100 轮进行指数参数平均，E100 冻结。

冻结模型在完整源训练集的准确率为 2800/2800（100.00%），源验证集 9022/12000（75.18%）；目标域 clean 由独立 truth-last 评分，19868/30000（66.23%），Macro-F1 66.14%。无标签数据全程接受／曝光 21405/560000（3.82%）。

[目标域独立评分](E:/type10-7/local_artifacts/20261206-phase1-lora-star-b-full8192-pl095-s2026092702-r03/readout/scores-star_b-2026092702.json)。该结果为单种子；目标基准此前已在本对话的其他实验中使用。
