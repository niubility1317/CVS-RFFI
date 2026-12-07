# Receiver-agnostic RFFI 星地增强及 PL0.95 全对比矩阵

- run_id：`20261207-phase1-ra-pl095-practical-m105-r01`
- group_id：`phase1-receiver-agnostic-pl095-practical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING；训练进行中，预测和评分等待各行训练完成。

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

2026-12-07 用户明确指定本次使用 clean 和六种 practical 环境测试，无需额外的 `leo_weak` 信道测试。逐环境报告 accuracy 和 macro-F1，并按既有预测冻结、独立评分和结果登记流程完成实验。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

实现工作树：`E:/codex/home/worktrees/ra-pl095-wisig/CVS-RFFI-repo`。本地登记字段校验通过，针对性测试覆盖 105 行、阈值和梯度掩码、目标真值不进入预测配置，以及 GPU 准入。2026-12-07 用户明确要求在显存足够时直接启动；调度实时检查已有计算进程和剩余显存，至少剩余 11000 MiB 才准入，每卡最多 1 条本 run worker，最多同时 2 条 GPU worker，不干预其他 owner 进程。

2026-12-07 用户在获知独立 P0/P1 审查尚未完成后明确同意本次直接启动；该独立审查未执行。代码和登记的提交、推送状态以 Git 为准。发布后核实 source-only smoke、PID/GPU/日志；不得将登记当作已启动。

源域 smoke 已读取 Main split 同契约历史真实 checkpoint 并对合法 U_s IQ 前向，2026-12-07 启动时通过；该 checkpoint 仅用于 smoke，不作为本次模型初始化。

## 启动核验（2026-12-07）

- 发布提交 `73a189722525e38956e0d5e51b637fac9e94412d`；N607 独立读回 controller PID 1265780，运行目录和命令符合本 run。
- Main split 种子 2026092701 和 2026092702 分别由 PID 1265925 / GPU 7、PID 1265926 / GPU 2 训练。两个进程及实际 GPU 占用已核实；日志分别增长到第 26 轮和第 24 轮。
- 种子 2026092701 的第 26 轮读取 U_s 6300 条，0.95 阈值接受 1263 条。属于训练期曝光记录，最终测试指标尚未产生。
- 调度状态和逐行输出根：`/home/szu2070436088/2510044040/CV-SincNet/runs/20261207-phase1-ra-pl095-practical-m105-r01`。剩余行依配置依次启动，冻结预测后独立评分。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
