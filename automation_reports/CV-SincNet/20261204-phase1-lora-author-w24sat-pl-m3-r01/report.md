# LoRa 论文网络加 W24 同源星地增强和 PL0.80

- run_id：`20261204-phase1-lora-author-w24sat-pl-m3-r01`
- group_id：`phase1-lora-author-w24-satellite-augmentation`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING；源 L 星地缓存完成，首个 seed 已开始训练。

## 目的与对照

Retain the author CIS and receiver-adversarial method plus PL0.80; add the exact W24 two-draw labeled-source Full satellite augmentation and CE.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

- 训练时保留论文网络的 8192 点原始 IQ、CIS 谱图、RX 对抗目标、作者 AWGN 和 PL0.80；与上一轮相同为 96 轮监督加 16 轮 PL。
- 只对有标签源 L 增加 W24 的星地信道：6 个 practical 场景、两组 draw、相同生成 seed 和样本对应关系，按 epoch 交替；每步加 0.5 倍星地 TX CE，标签平滑 0.01。真实源 smoke 会将重建结果与既有 W24 增强缓存抽样核对。
- 本次沿用论文方法的每批 64 个有标签包、每轮 88 步，以匹配上一轮；W24 原版有标签采样为按 TX/RX 分层、通常每批 32 个包，因此星地数据抽样和每轮曝光量不同。
- 所有 seed 从零训练；先按源 V 固定 pilot，并按预登记 20% 门槛决定扩展后，再访问目标。目标仍为前一轮 clean、15 个未见接收机、每台 2000 包。原目标 benchmark 与前一轮成绩已经公开，本次是相同数据的后续对比。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

- 独立 P0/P1 审查及星地 CE 标签平滑问题的定点复核通过；相关测试 15 项通过。N607 启动后先进行真实源数据和 W24 参考缓存核对，再生成只含源 L 的完整 8192 点星地视图缓存。
- 2026-12-04 19:02（香港时间），独立核验 N607 控制器 PID 1388779、工作目录及缓存进程；两条源样本分别对应两次 draw，重建的 W24 输入与历史缓存相符。缓存生成日志持续增长。证据：`E:/type10-7/local_artifacts/lora_w24sat_20261204/launch_readback.json`。
- 19:04 核验训练 worker PID 1392330，GPU 3；源 L 星地缓存已完成，训练日志增长。证据：`E:/type10-7/local_artifacts/lora_w24sat_20261204/training_readback.json`。

## 结果与覆盖

seed 2026092702 已独立评分：clean 26085／30000＝86.9500%，Macro-F1 86.6726%；同 seed 未加星地增强的论文 PL0.80 为 84.5733%，提高 2.3767 个百分点。所选 E100 接受 1474／5632 次伪标签曝光；其余两个 seed 正在进行。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
