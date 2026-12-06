# WiSig R07 信道估计与内部实增益联合训练

- run_id：`20261128-phase1-wisig-r07-action-joint-s2026112925-r01`
- group_id：`phase1-wisig-r07-action-internal-real-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：SOURCE_SCREEN_SCORED；未达到预登记晋级条件。

## 目的与对照

冻结 R02、R17 先验和 WiSig 实增益，只用源 U 真实 Full 低城区配对联合训练 R07 信道估计与内部三方向增益。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
归档传输校验和远端编译通过；控制器 PID 3800210、训练进程 PID 3800222；实际 GPU、命令与真实权重首步已核实。执行提交 `c919c0ffccdc3d652bc6196f1ceef63df07fd98a`。

## 结果与覆盖

训练完成 1500 步，源 U 低城区 Full 池 7517 条、曝光 24000 次；耗时 829.24 秒，峰值 CUDA 分配 429783040 字节。完整 R17 有 4665073 参数，新增头 11555 参数；R07 可训练，R02 和 R17 先验冻结。训练未读取 F、TX 标签、V 或目标数据。

固定 RX3 三日期各 100 包 clean／low urban 预测后独立评分。low urban 直通、R17、实增益、第一版融合、低城区版和 R07 联合版正确数分别为 172、242、147、239、242、244；clean 依次为 290、289、288、289、289、289。相对 R17 改对 2、改错 0，净增 2 包，两半区各净增 1 包，配对 bootstrap 95% 区间 [0, +5] 包；clean 与 R17 持平。因两个半区均少于各净增 2 包的预登记门槛，未晋级。

前 3600 条筛查记录和 1 条技术探针已排除。源 V 和历史目标基准已有曝光；固定 DURA v1 与目标七景对照待完成。

## 交接

保留权重及筛查结果；后续候选重新固定源训练和筛查范围。
