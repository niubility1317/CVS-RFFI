# LoRa 论文接收机对抗网络加 PL0.80

- run_id：`20261204-phase1-lora-authorra-pl-m3-r04`
- group_id：`phase1-lora-receiver-agnostic-author-pl`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING；首个 PL0.80 模型正在 N607 训练。

## 目的与对照

Shen 等作者 CIS、九层残差网络和 TX/RX 对抗训练，增加源域选定阈值 0.80 普通 PL；复用 r03 匹配监督版。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

- 论文作者 CIS 与 TX/RX 接收机对抗网络，使用普通 PL、权重 1、阈值 0.80；96 个监督轮次后运行 16 个 PL 轮次。匹配的纯监督对照复用 r03 的相同 seed 行，监督数据、优化器及预算匹配。
- r03 的阈值 0.95 在全部 22528 次 U 曝露中接受 0。2026-12-04 18:02:10（香港时间）、目标预测前，以 r03 源训练检查点在 1024 个源 U 包上评估置信度，阈值 0.80 接受 322 个；由此固定 r04 阈值。未使用源 U 的 TX 真值，决定记录在 `configs/lora_author_pl80_source_decision_20261204.json`。
- seed 2026092702 的源 V 冻结结果达到 20% 后，才决定扩展 seed 2026092701/03，再访问本候选的目标输入；每行预测固定后独立 truth-last 评分。
- 训练采用作者 AWGN；W24 的 95.22% 模型采用源端星地增强，方法比较保留这一差异。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

- r04 的专用入口、阈值、单 PL 行配置、与 r03 SUP 对照匹配关系及源域先决策流程已通过一次独立 P0/P1 审查；定向测试通过。
- 用户在得知 GPU 资源繁忙后要求直接使用 N607；每卡最多启动本 run 的一条训练或预测进程，启动前核实空闲显存和进程容量。r03 健康运行保持。
- 2026-12-04 18:09（香港时间）控制器 PID 1288660、训练进程 PID 1289388；已核实 CWD、训练配置、GPU 3、source-only smoke 和 epoch 日志增长。读回：`E:/type10-7/local_artifacts/lora_author_ra_pl_20261204/post_launch_r04_readback.json`。

## 结果与覆盖

seed 2026092702 已评分：PL0.80 clean 为 25372/30000＝84.5733%，Macro-F1 83.5744%；所选 E108 接受 2097/16896 条伪标签，接受率 12.4112%。r03 同 seed 的监督版为 24579/30000＝81.93%，Macro-F1 81.2873%。其他两个种子继续运行；这是单 seed 配对结果。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
