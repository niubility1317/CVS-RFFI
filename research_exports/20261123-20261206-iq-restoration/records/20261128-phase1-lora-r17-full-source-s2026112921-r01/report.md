# LoRa 锚点展开与原生 Full 低城区源训练

- run_id：`20261128-phase1-lora-r17-full-source-s2026112921-r01`
- group_id：`phase1-lora-r17-full-source-anchor-unroll`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：SOURCE_SCREEN_SCORED；未达到预登记晋级条件。

## 目的与对照

冻结实增益、R02/R07/R17 和 E104；使用固定源 L/U 包的原生 Full 低城区配对训练三方向锚点展开。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
归档传输校验和远端编译通过；控制器 PID 3785316、训练进程 PID 3785329。1024 条源配对生成完成，源物理 ID 已保存；真实权重首步及 GPU 进程已核实。执行提交 `b8a8547ffb99fef27bbab6f2254aff7cd0cc194f`。登记事件已写入；共享索引更新遇锁，原始登记及事件保留。

## 结果与覆盖

训练使用 512 条源 L 和 512 条源 U 的固定 Full 低城区配对，配对生成耗时 38.07 秒；1500 步中源 L／U 各曝光 3000 次，U 伪标签接受 2710 次，训练耗时 788.54 秒，峰值 CUDA 分配 1012175360 字节，新增头 11555 参数。训练未读取 U 真值、V 或目标数据。

固定 RX b200_1 排除先前 1560 包后的 300 包 clean／low urban 预测，再独立 CPU 评分。low urban 直通、LoRa R17、实增益和候选正确数分别为 127、71、180、179；clean 四者均为 298。相对实增益改对 1 包、改错 2 包，净减 1 包，两个半区为 +1、−2，配对 bootstrap 95% 区间 [−5, +2] 包；clean 持平，未通过预登记门槛。

E104 历史选模使用源 V，目标基准已有曝光；DURA v1 的 LoRa 匹配对照与目标七景待完成。

## 交接

保留训练产物及负结果；后续候选重新固定来源和源域筛查物理包。
