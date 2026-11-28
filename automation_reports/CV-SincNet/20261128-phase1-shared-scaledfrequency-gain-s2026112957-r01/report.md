# 共同归一频率尺度的逐频 MAP 恢复

- run_id：`20261128-phase1-shared-scaledfrequency-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧源 U 教师指导训练运行中；性能待已曝光目标开发样本测试。

## 目的与对照

共同逐频 MAP 网络按包长调整卷积间距使归一频率覆盖一致，保留 LoRa 原生幅度输入，两数据集源 U 各训固定 1000 步。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 代码 `ed1b568af4f6d23f4b8a717fcd9ceea04509cd08`，单归档传输 VERIFIED、远端编译 PASS；控制器 PID 117277、LoRa PID 117294/GPU 2、WiSig PID 117295/GPU 3，已核实进程 CWD、GPU、日志增长及两侧真实 checkpoint 无查询 smoke，独立 P0/P1 审查通过。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。

共同逐频实增益网络按包长调整卷积 dilation：WiSig 256 点用 1、LoRa 8192 点用 32，均对应 1/256 的归一化频率间距；参数形状和共同物理求解保持，LoRa 实增益专家使用原始包幅度。两侧各自合法源 U、冻结教师和独立权重训练固定 1000 步，隐藏 U 真值；本运行不读取源 V 或目标，目标数据和统计不参与训练、阈值拟合或选权重。历史目标结果及 Full/Main 已曝光，下一轮有意复用既有开发筛查包以保留未使用物理样本；任何晋级前须在预留样本复核。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
