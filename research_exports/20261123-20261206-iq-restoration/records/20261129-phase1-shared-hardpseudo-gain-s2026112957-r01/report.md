# 困难源伪标签加权的三先验共同 MAP 恢复

- run_id：`20261129-phase1-shared-hardpseudo-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧源 U 教师指导训练已冻结，已曝光目标筛查两侧均未通过。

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

LoRa 和 WiSig 分别完成 1000 步，耗时 1274.17/784.52 秒，峰值显存 1267480064/408846848 字节；共同增益模块 14244 参数、三个可训练先验 2507526 参数，R17 总计 4665073 参数。训练各自独立，源 U 教师分别为 LoRa W24 E104、WiSig Tri-SIG-TIME SSL F0 默认头。高置信伪标签接受 1853/2002、15450/16016，其中当前输出错误 383、812；计数各含一次 smoke batch。分别使用 2000/16000 个训练曝光，U TX、源 V、目标读取均为 0。各自 `gain.pt`、`prior_last.pt` 和 `fit.json` 位于 N607 `runs/20261129-phase1-shared-hardpseudo-gain-s2026112957-r01/{lora,wisig}/`。真实目标筛查见[配对报告](../20261129-phase1-shared-hardpseudo-target-pilot-s2026112957-r01/report.md)。

固定源 U clean 教师伪标签置信度阈值 0.95；当当前恢复输出与伪标签不同时，伪标签交叉熵乘以 5，整体 CE 权重 0.2，按接受样本数归一并裁剪全局梯度。教师为各数据集的冻结默认头；真实 U TX 标签、源 V 和目标不参与训练或选权重。训练共同逐频 MAP 和原 R17 三先验，固定 1000 步，记录接受量及当前输出错误数量。历史目标结果已曝光；后续复用已曝光同包筛查，保护预留物理样本。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
