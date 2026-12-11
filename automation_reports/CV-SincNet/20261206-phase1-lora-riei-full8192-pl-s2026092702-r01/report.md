# LoRa riei 最佳源训练配方的 2×8192 输入

- run_id：`20261206-phase1-lora-riei-full8192-pl-s2026092702-r01`
- group_id：`phase1-lora-full8192-best-source-train`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：已完成源域冻结、目标 clean 预测和独立评分（详见下文及 events.jsonl）

## 目的与对照

用户指定：沿用该方法已有最高源训练准确率配方，改用完整 2×8192 IQ，从零训练单种子。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

已完成源训练、源验证及目标 clean 评分；准确率和证据见下方独立评分结果。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 输入与复用的训练配方

本行输入为完整 2×8192 IQ，训练从零开始；沿用 20261206-phase1-lora-riei-cosine-e200-pl-s2026092702-r11 的方法配方，该版本完整源训练准确率为 91.25%。源端星地增强、PL 与原模型机制保留，目标接收机及源/目标物理划分保持。

本机真实源数据和强制全接受 PL 的前向、反向及权重保存／加载 smoke 已通过，峰值显存 2963915264 字节；正式训练阈值仍使用原配方。GPU 策略：GPU0，空闲显存至少 5000 MiB，allocator 上限 .25；资源不足时后台等待。

RIEI 保留 200 轮双 Adam 余弦日程和交替损失；encoder 重计算保持 BN 更新。

## 发布前验证

17 项定向检查通过；本机真实源数据的完整 8192 点、实际批次和全接受 PL smoke 已通过。独立 P0/P1 审查通过，训练配置保持 source-only，目标预测冻结后独立评分。

## N607 运行核验

发布 commit `10843fdff7de211828a35377618db080e5aa7abf`；发布压缩包传输 VERIFIED，远端编译 PASS。GPU 0，控制器 PID 3932269、训练 PID 3933082，远端 2×8192 真实源数据及全接受 PL smoke PASS，峰值显存 2691809792 字节。冻结后独立评分进程 PID 30484，无窗口后台运行。

## 独立评分结果（2026-12-06）

训练集 2424/2800（86.57%），验证集 7655/12000（63.79%），目标 clean 13211/30000（44.04%）。冻结 epoch 198，PL0.95。

训练集与验证集均对冻结模型按 clean 测量；目标测试为 15 个接收机、30000 个 clean 包的独立 truth-last 评分。

## RIEI 历史版本整理（2026-12-06）

详见 [各输入与训练版本的源域及目标域结果](riei_version_results_20261206.md)。

## LoRa 正式对照指定（2026-12-12）

用户指定 RIEI：2×8192 IQ、源端星地增强、PL 0.95 为该 LoRa 划分的正式对照版本。[正式版本配置](../../../configs/riei_lora_current.json) 固定现有单种子 checkpoint 及评分记录。目标基准在指定前已暴露。
