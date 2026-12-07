# Receiver-agnostic RFFI 星地增强及 PL0.95 全对比矩阵

- run_id：`20261207-phase1-ra-pl095-practical-m105-r01`
- group_id：`phase1-receiver-agnostic-pl095-practical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED；训练、预测和评分均未启动。

## 目的与对照

35 种已登记的 WiSig 数据设置，逐设置三个模型种子，从零训练并独立评分。

- 主论文设置：Main、两种接收机重划分、10 类、1% 和 5% 标签，以及 1、2、3、4、6 个源接收机，共 11 种。
- 补充设置：3 档标签预算、16 组等样本量接收机组合、4 组日期留出及 1 组日期前推，共 24 种。
- 每种设置的模型种子为 2026092701、2026092702、2026092703，总计 105 条训练行。每行对应一次独立预测和评分。
- 既有监督对照在主设置上具有 3 个对应种子；补充设置的既有监督对照只有种子 2026092701。额外两个种子的本次结果可用于报告本方法的变异，现阶段缺少对应种子的监督对照，分析时应明确披露。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

所有识别模型按对应 source contract 从零初始化，使用原 r04 `paper_pdp_half`、SGD 和固定 50 轮，取第 50 轮；有标签源样本按既有实现使用 clean 与星地增强视图，星地 TX 交叉熵权重 0.68。从第 26 轮起，每个有标签批次附加一个源域无标签批次，使用同一网络的 clean 预测生成普通硬伪标签，置信度阈值 0.95、损失权重 1，逐轮记录无标签曝光与接受数。无标签 TX 真值、目标样本和历史目标分数均不参与训练或选模。

主论文设置沿用 clean 和六种 practical 视图、cross-date/cross-RX/cross-both 及既有冻结 DURA-LU 对照；补充设置沿用原始对应视图和目标划分，仅用 raw 读出。目标预测冻结后由独立评分程序关联真值。

2026-12-07 用户提供的项目规则还要求训练后的每行分别完成 `leo_clear_weak`、`leo_low_elev_weak`、`leo_rain_weak` 评测。当前代码仅排入 clean 和六种 practical，三种 weak 场景的数据及评测链接入尚未完成；应补齐并保存逐场景指标后再将实验标记为完成。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

实现工作树：`E:/codex/home/worktrees/ra-pl095-wisig/CVS-RFFI-repo`。本地登记字段校验通过，针对性测试覆盖 105 行、阈值和梯度掩码、目标真值不进入预测配置，以及 GPU 准入。2026-12-07 10:39 香港时间的只读检查显示 N607 各 GPU 均有其他计算进程；调度按显存至少 11000 MiB 且计算进程少于 2 条准入，对进程用途未知时按训练处理，每卡最多 1 条本 run worker，最多同时 2 条 GPU worker。

发布前仍需一次独立 P0/P1 审查；侧边对话禁止调用子代理，当前未完成独立审查。代码和登记的提交、推送状态以 Git 为准。随后按项目流程执行 source-only smoke、发布并读回 PID/GPU/日志；不得将当前登记当作已启动。

源域 smoke 已补充读取 Main split 同契约历史真实 checkpoint 并对合法 U_s IQ 前向；该 checkpoint 仅用于 smoke，不作为本次模型初始化。实际远端 smoke 尚未执行。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
