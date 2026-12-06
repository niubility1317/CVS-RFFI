# WiSig R17 内部实增益与展开先验联合训练

- run_id：`20261128-phase1-wisig-r17-internal-joint-s2026112917-r01`
- group_id：`phase1-wisig-r17-internal-gain-joint`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：SOURCE_SCREEN_SCORED；未达到预登记晋级条件。

## 目的与对照

冻结 R02/R07 和 WiSig 实增益，使用实际 Full 低城区源 U 配对联合微调 R17 三个先验及内部三方向增益。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
归档传输校验和远端编译通过；控制器 PID 3770291、训练进程 PID 3770305，已核实实际 GPU、命令和真实 checkpoint 首步。执行提交 `07527481cffb0f81942b917845259500ed81e554`。

## 结果与覆盖

训练完成 1500 步，源 U 低城区 Full 池 7517 条、曝光 24000 次；耗时 806.12 秒，峰值 CUDA 分配 348404224 字节。完整 R17 有 4665073 参数，新增头 11555 参数；R02／R07 冻结，R17 三个先验可训练。训练未读取 F、TX 标签、V 或目标数据。

固定 RX1 三日期各 100 条 clean／low urban 预测后独立 CPU 评分。low urban 直通、R17、实增益、第一版融合、低城区版和联合候选正确数分别为 186、273、164、267、273、271；clean 六者均为 298。相对 R17 改对 4 包、改错 6 包，净减 2 包，两半区分别为 −3、+1 包，配对 bootstrap 95% 区间 [−8, +4] 包；clean 与 R17 持平。未达到预登记晋级门槛。

前 3300 条筛查记录和 1 条信道技术探针已排除。源 V 历史及目标基准均已有曝光，固定 DURA v1 与目标七景对照待完成。

## 交接

保留此版本及负结果；后续方案另行固定源训练和筛查范围。
