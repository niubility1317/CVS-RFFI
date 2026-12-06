# WiSig source residual simulation at registered carrier

- run_id：`20261128-phase1-wisig-matched-carrier-s2026113433-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Continue fixed s3297 R07 and real gain on two source U low-urban residual views simulated at the registered target physics carrier 2450 MHz.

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

## 启动证据

源 U 物理包生成两次独立低城区 residual/post-sync/noEQ 模拟，频率 2450 MHz、带宽 25 MHz，匹配历史目标信道登记配置；源采集及原父版模拟为 2462 MHz。频率取自已登记物理配置，训练不读取目标信号、统计或标签。两个视图共用源 U 包，使用不同模拟命名空间；F/TX/V/伪标签均不读取。

独立真实 s3297 权重及源 U batch 16 首步通过，两个生成视图有限且不同，R07 和增益方向有梯度，R02/prior 无梯度，峰值显存 769228288 字节。N607 发布归档 VERIFIED、远端编译 PASS；dispatcher PID 138354，worker PID 138366，GPU 0，已完成 1039 包两次视图生成并进入训练。固定 1500 步后在预登记 s3441 做目标开发面板筛查。
