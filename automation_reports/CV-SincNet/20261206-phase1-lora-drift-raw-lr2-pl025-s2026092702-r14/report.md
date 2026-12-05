# LoRa DRIFT 原公式学习率对照

- run_id：`20261206-phase1-lora-drift-raw-lr2-pl025-s2026092702-r14`
- group_id：`phase1-lora-drift-source-training-fix`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

在相同 PL0.25、原 DRIFT 核心公式和 200 轮预算下，将 Adam 学习率加倍以检验源域收敛。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 源域诊断与调整

前一 DRIFT 200 轮训练在 PL 启用前第 175 轮，固定 500 条源 L 的准确率最高约 60.8%；仅减小 PL 权重主要作用于最后 16 轮。本行与并行 r12 完全匹配，仅将 Adam 初始学习率从 0.0001 提至 0.0002，以检验源域优化速度；原分离公式、权重 0.0002、PL0.6／权重 0.25、星地增强和 200 轮均保持。先前目标 benchmark 已暴露，本次决定依据源域曲线。

本机真实源 L/U、星地数据的 32 包全接受 PL smoke PASS，峰值显存 121082368 字节；正式阈值 0.6。10 项定向检查和一次独立 P0/P1 审查通过。

## 启动与运行核验

- 2026-12-06：N607 GPU5，控制器 PID 3438148、训练 PID 3438271；远端真实源数据 smoke 通过，训练日志已增长至第 10 轮。训练工作目录和命令已独立核对。
- 发布 commit `9b48d86ed4b07616ca29056382a3af587dc3d8a3`；release 压缩包本地与远端校验一致，远端编译通过。
- 本机隐藏后台评分 PID 14060；等待本行全部目标预测冻结后才接入真值。
