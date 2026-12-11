# author LoRa 单种子 PL 0.95

- run_id：`20261206-phase1-lora-author-w24sat-pl095-s2026092702-r02`
- group_id：`phase1-lora-comparison-pl095`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：已完成源域冻结、目标 clean 预测和独立评分（详见下文及 events.jsonl）

## 目的与对照

按用户要求，原训练配置保持并将伪标签置信度阈值设为 0.95，从零训练单种子，完成 clean 预测与独立评分。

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

## 发布前核验（2026-12-06）

- PL 置信度阈值 0.95；模型种子 2026092702；按现有数据划分从零训练。
- 阈值和 2×8192 适配测试：10 项通过。独立 P0/P1 审查通过。
- 预登记使用原 52×126 信道无关谱图和来源已验证的源 L 星地缓存；发布入口先执行真实源数据和 checkpoint 试运行。

## 发布后状态（2026-12-06）

VERIFIED：N607 源数据和星地缓存试运行通过；调度器 PID 4055024 正在等待 GPU1 至少 8192 MiB 空闲。

- 发布 commit：`832b888c6b4ba0ac1ec76506f369f0c14d8c1486`。归档传输核对通过、远端编译通过；冻结预测后由后台评分器独立评分。

2026-12-06 更新：GPU1 已满足原条件，r02 自动进入训练；运行保留，未替换。

## 独立评分结果（2026-12-06）

冻结模型源训练集补算 2625/2800（93.75%），验证集 10976/12000（91.47%），目标 clean 24329/30000（81.10%）。冻结 epoch 100，PL0.95。源训练集补算见本地 readout/source_l_frozen_eval.json。

训练集与验证集均对冻结模型按 clean 测量；目标测试为 15 个接收机、30000 个 clean 包的独立 truth-last 评分。

## LoRa 正式对照指定（2026-12-12）

用户指定 LoRa 论文方法：52×126 CIS、源端星地增强、PL 0.95 为该 LoRa 划分的正式对照版本。[正式版本配置](../../../configs/lora_author_current.json) 固定现有单种子 checkpoint 及评分记录。目标基准在指定前已暴露。
