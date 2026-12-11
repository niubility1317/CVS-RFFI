# LoRa STAR B 使用 PAMF W24 输入及 PL 0.95

- run_id：`20261207-phase1-lora-star-b-w24-pl095-s2026092702-r01`
- group_id：`phase1-lora-comparison-w24-input`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（训练、冻结预测和独立评分已完成）

## 目的与对照

采用与 PAMF W24 相同的 8×2×432 物理输入，按原顺序展平为 STAR 2×3456；从零训练单种子，保留 STAR B 机制、源星地增强和 PL 0.95，完成 clean 目标测试。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

已完成结果见下方“2026-12-07 完成与评分”。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 最小预登记

- 代码与配置 commit：`2b32528daf7cd89962e8424b2721203473f5c267`。
- 物理输入：与 PAMF W24 同一已验证的每包 8 个 chirp；每个 chirp 包含 384 点中心 IQ，以及原生首尾各 24 点，形状 8×2×432。按原顺序重排为 2×3456，保留 W24 原始单位化，不增加 PAMF 的可学习分支；STAR 按自身规则构造 IQ/FFT 输入。
- 源 L/U/V = 2800/25200/12000，物理划分 `lora_rx5_main_v1:392005`，模型 seed 2026092702；U 的 TX 标签始终隐藏。训练从零初始化。
- 复用 W24 原 clean 源缓存及相同 L_s 两次星地增强缓存；U_s 使用已登记 STAR 源端星地缓存，再经同一 W24 处理。L/U/V 与两次 L_s 星地视图抽样核对均逐值一致。
- STAR B 按先前用户指定版本保留双置信度 PL、源教师、双 BN、随机分类头、域损失及其优化机制。PL 阈值 0.95；100 轮，L/U 批量 16/32，教师 E40 冻结，CE 日程至 E55，E76–E100 指数平均。无 W24 分类分支或额外拟合头。
- 单行 clean 预测：15 个目标 RX、每个 2000 个数据包；训练冻结后按相同 W24 输入预测，完整预测后独立 truth-last 评分。该目标基准此前已在本对话暴露。
- N607：GPU 0、6、2、1、7、3、5 中实际可用、空闲显存至少 8000 MiB 的一张；仅一个本 run GPU worker，不停止其他 owner。
- 环境和远端工作目录：`/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python`，`/home/szu2070436088/2510044040/CV-SincNet/releases/20261207-phase1-lora-star-b-w24-pl095-s2026092702-r01-release`。
- 启动：`C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -u -m experiments.pamf_lora_main.star_b_w24_delivery publish --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --output "E:/type10-7/local_artifacts/20261207-phase1-lora-star-b-w24-pl095-s2026092702-r01/release" --context "E:/type10-7/local_artifacts/lora_main_20261121/phase1_runtime_source.json" --ssh-config "E:/type10-7/tools/n607_ssh_config"`。
- 输出：`/home/szu2070436088/2510044040/CV-SincNet/runs/20261207-phase1-lora-star-b-w24-pl095-s2026092702-r01`；日志：`/home/szu2070436088/2510044040/CV-SincNet/runs/20261207-phase1-lora-star-b-w24-pl095-s2026092702-r01/logs`；独立评分：`E:/type10-7/local_artifacts/20261207-phase1-lora-star-b-w24-pl095-s2026092702-r01/readout`。
- 停止规则：仅本 run 的源数据协议、真实源 smoke、训练进程或冻结预测发生技术错误时停止该 run；既有任务与输出保持。
- 定向测试 32 项通过；本机真实 L16/U32 全接受分支、源教师及 checkpoint 往返通过，训练配置阈值仍为 0.95。独立 P0/P1 审查与一次针对 NumPy/PyTorch 兼容修复的定点复核通过。

## 启动读回（2026-12-07）

N607 GPU 0：控制器 PID 1185708，训练 PID 1186465；已核对进程工作目录、完整命令、实际配置和 GPU 显存占用。远端真实 L16/U32、全接受分支与 checkpoint 往返 smoke 为 PASS，实际输入 2×3456，正式 PL 阈值 0.95，源训练全程不读取目标或 U_s TX 真值。

本机独立 scorer PID 36288 无窗口运行，等待 15 台目标接收机的预测全部冻结后评分。发布归档传输 VERIFIED，远端编译 PASS；启动后的完整结果见下方。

首轮训练日志已增长：E1 完成，固定 500 条源训练／验证子集各为 50／500，L/U 星地视图与 U 曝光有实际计数。教师在 E40 冻结，首轮伪标签接受为 0 符合日程；完整集与目标分数待训练结束。

## 2026-12-07 完成与评分

100 轮训练已完成，冻结第 76 至 100 轮的指数参数平均模型。完整源训练集准确率为 2800/2800（100.00%），源验证集为 10592/12000（88.27%）。

15 个目标接收机的 30000 条 clean 预测固定后独立评分，准确率为 24765/30000（82.55%），Macro-F1 为 82.54%。源 U 的伪标签全程接受 71450/560000 次曝光（12.76%），实际训练阈值为 0.95。单种子 2026092702；目标基准此前已暴露。

对照同 seed 的 STAR B 2×8192、PL 0.95：源训练／验证／目标 clean 分别为 100.00%／75.18%／66.23%，目标测试相差 +16.32 个百分点；输入和模型处理长度不同。

[冻结模型源域指标](E:/type10-7/local_artifacts/20261207-phase1-lora-star-b-w24-pl095-s2026092702-r01/readout/source-complete-star_b-2026092702.json)；[目标域独立评分](E:/type10-7/local_artifacts/20261207-phase1-lora-star-b-w24-pl095-s2026092702-r01/readout/scores-star_b-2026092702.json)。

## 2026-12-12 LoRa STAR 正式版本

用户指定本 run 的 STAR B＋W24 输入、PL 0.95 为 LoRa 数据集当前 STAR 正式对照，范围为 `lora_rx5_main_v1:392005`。正式方法、原生 STAR 双置信度机制、E76–E100 平均权重与目标 clean 指标固定在 [STAR LoRa 版本配置](../../../configs/star_b_lora_current.json)。该指定发生在测试结果报告之后，仍为已暴露基准上的单种子结果。
