# LoRa 论文接收机对抗网络加普通伪标签半监督

- run_id：`20261204-phase1-lora-authorra-pl-m3-r03`
- group_id：`phase1-lora-receiver-agnostic-author-pl`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED；三个种子、六个监督及 PL0.95 行均完成冻结预测和独立评分。

## 目的与对照

Shen 等作者 CIS、九层残差网络和 TX/RX 对抗训练，配对原监督版及普通 PL 版；与已完成 W24 clean 直接识别比较。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

- 论文作者网络在 PyTorch 中按公开结构移植；输入为作者信道无关谱图。Sup 行仅训练 TX/RX 监督和接收机梯度反转，PL 行在相同模型与预算上于第 97 至 112 轮加入源域普通伪标签，阈值 0.95、权重 1。两行分别记录所选检查点和完整训练的 PL 接受数。
- 两个 seed 2026092702 的 pilot 均按源 V 规则冻结，二者准确率均达到 20% 才在任何目标输入访问前固定扩展 seed 2026092701/03。未达到时只报告两条 pilot。
- 两方法均使用作者 0 至 49 dB AWGN；W24 的 95.22% 结果使用源端星地增强，跨方法解释保留该训练增强差异。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

- r01 在 N607 源域 smoke 因 PyTorch 2.1 和 NumPy 2.2 直接转换报错而停止，未开始训练或访问目标。r02 使用缓冲区转换，通过真实源 smoke 后等待 GPU。
- 用户获知 N607 各卡已有任务后要求“607直接启动”；r03 保留原方法与矩阵，每次只启动本 run 的一条 GPU 训练或预测进程，并在至少 8192 MiB 空闲和现存计算进程少于 4 条时启动。候选列表原计划优先 GPU 6，但共用调度器按 GPU 编号选择符合条件的卡，首行实际选择 GPU 2。任何其他任务保持原状。
- 独立审查与针对两项具体问题的定点复核通过；PL/Sup 训练、预测与评分产物按 variant/seed 隔离，目标真值由独立评分器在相应行冻结后读取。
- 2026-12-04 17:55（香港时间）控制器 PID 1262156、训练进程 PID 1262397；已核实 CWD、训练配置、GPU 2、source-only smoke 和 epoch 日志增长。读回：`E:/type10-7/local_artifacts/lora_author_ra_pl_20261204/post_launch_r03_readback.json`。

## 结果与覆盖

clean 单包准确率：监督版 seed 2026092701/02/03 分别为 79.9300%、81.9300%、78.4300%，均值 ± 样本标准差为 80.0967% ± 1.7559%。PL0.95 分别为 84.3600%、81.9167%、81.5500%，均值为 82.6089% ± 1.5275%。

PL0.95 的三个所选 checkpoint 均接受 0 条伪标签；训练阶段的无标签前向及随机增强仍可能改变后续随机数序列。这个结果是阈值未激活的对照，不用于声称 PL 产生收益。实际接受伪标签的 PL0.80 新候选见 r04，同 seed 监督行复用本 run。

每个模型均以 15 个未见接收机、每台 2000 包完成冻结预测和独立 truth-last 评分。完整结果见 `E:/type10-7/local_artifacts/lora_author_ra_pl_20261204/readout_r03/summary.json`；跨 run 配对汇总见 `E:/type10-7/local_artifacts/lora_author_ra_pl_20261204/combined_results.json`。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
