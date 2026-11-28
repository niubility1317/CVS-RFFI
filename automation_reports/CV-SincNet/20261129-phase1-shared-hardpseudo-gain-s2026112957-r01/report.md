# 困难源伪标签加权的三先验共同 MAP 恢复

- run_id：`20261129-phase1-shared-hardpseudo-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧源 U 教师指导训练运行中；真实性能待目标测试。

## 目的与对照

在共同逐频 MAP 与三先验训练中，对源 U 高置信 clean 教师标签下恢复输出错误的样本加权，固定 1000 步。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 代码 `1897e5c3137aec6f590fb621a65127cd1f6c6e6f`，单归档传输 VERIFIED、远端编译 PASS；控制器 PID 246170、LoRa PID 246315/GPU 3、WiSig PID 246316/GPU 2，已核实进程 CWD、GPU、日志增长及两侧真实 checkpoint 无查询 smoke；独立 P0/P1 审查通过。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。

固定源 U clean 教师伪标签置信度阈值 0.95；当当前恢复输出与伪标签不同时，伪标签交叉熵乘以 5，整体 CE 权重 0.2，按接受样本数归一并裁剪全局梯度。教师为各数据集的冻结默认头；真实 U TX 标签、源 V 和目标不参与训练或选权重。训练共同逐频 MAP 和原 R17 三先验，固定 1000 步，记录接受量及当前输出错误数量。历史目标结果已曝光；后续复用已曝光同包筛查，保护预留物理样本。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
