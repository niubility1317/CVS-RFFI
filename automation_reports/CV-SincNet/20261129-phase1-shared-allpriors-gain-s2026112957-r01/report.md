# 三步 R17 先验联合共同逐频 MAP 恢复

- run_id：`20261129-phase1-shared-allpriors-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧固定源训练及已曝光目标开发测试完成；两侧均未通过筛查。

## 目的与对照

保留各数据集冻结粗恢复和信道估计，联合训练三个 R17 展开先验及共同逐频 MAP，源 U 各训固定 1000 步。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 代码 `28973a53e6c835a06512ccdd488e57e5c195bf04`，单归档传输 VERIFIED、远端编译 PASS；控制器 PID 181180、LoRa PID 181229/GPU 2、WiSig PID 181230/GPU 3，已核实进程 CWD、GPU、日志增长及两侧真实 checkpoint 无查询 smoke，首末先验与相位／频率松弛网络梯度均通过。独立 P0/P1 审查通过。登记状态事件已写入；索引重建曾遇其他任务的 `.build.lock`，不影响实际运行。

## 结果与覆盖

两侧均完成固定 1000 步，权重与证据在 N607 `runs/20261129-phase1-shared-allpriors-gain-s2026112957-r01/{lora,wisig}/{gain.pt,prior_all.pt,prior_last.pt,fit.json}`。LoRa batch 2，训练 1249.73 秒、CUDA 峰值 1267480064 字节；WiSig batch 16，训练 722.53 秒、峰值 408846848 字节。共享相位、增益与逐频松弛网络 14244 参数；三个可训练先验共 2507526 参数，完整 R17 4665073 参数。包括一次 smoke 的源伪标签接受量分别为 1853/2002、15450/16016；未读取 U 真 TX。上述参数未含全部父专家与教师，端到端参数及时延待测。

两数据集各自合法原 R17 的三个展开先验全部参与训练，粗恢复和信道估计保持冻结；共同逐频 MAP、LoRa 原生专家输入幅度与源教师伪标签指导保持。更新后的 R17 相对原模型逐包 RMS 修正上限预先设为 25%，融合先验另有 5% 上限，最终输出无单独上限。各数据集合法源 U 各训固定 1000 步，不读取 U 真 TX、源 V 或目标。[目标开发筛查](../20261129-phase1-shared-allpriors-target-pilot-s2026112957-r01/report.md)复用已曝光同包，LoRa 低城区 115/200 对实增益 118/200，WiSig 179/259 对 R17 182/259，两侧均未通过筛查。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
