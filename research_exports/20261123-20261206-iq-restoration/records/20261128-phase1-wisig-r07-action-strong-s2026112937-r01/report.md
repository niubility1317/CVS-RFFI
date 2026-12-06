# WiSig R07 较强源域适配与内部实增益

- run_id：`20261128-phase1-wisig-r07-action-strong-s2026112937-r01`
- group_id：`phase1-wisig-r07-strong-action-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：SOURCE_SCREEN_SCORED；未达到预登记晋级条件。

## 目的与对照

冻结 R02、R17 先验和 WiSig 实增益，以原始 R17 初始化；提高 R07 学习率并减弱受扰输出保持，源低城区 Full 配对训练。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
归档传输校验和远端编译通过；控制器 PID 3825059、训练进程 PID 3825077，已核实实际 GPU、命令及真实 checkpoint 首步。执行提交 `e9cb55ff8148c88223fd643f788d9f90b3ec5a14`。

## 结果与覆盖

训练完成 1500 步，源 U 低城区 Full 池 7517 条、曝光 24000 次；耗时 778.04 秒，峰值 CUDA 分配 429783040 字节。完整 R17 有 4665073 参数，新增头 11555 参数；R07 可训练，R02 和 R17 先验冻结。训练未读取 F、TX 标签、V 或目标数据。

固定 RX4 三日期各 100 条 clean／low urban 预测后独立评分。low urban 直通、R17、实增益、第一版融合、低城区版、上一 R07 版和较强版正确数分别为 175、247、156、240、245、249、247；clean 依次为 296、296、297、296、296、296、296。较强版相对 R17 改对 1、改错 1，净变化 0，两个半区为 −1、+1，配对 bootstrap 95% 区间 [−3, +3] 包；相对上一 R07 版净减 2 包，clean 与 R17 持平。未通过预登记门槛。

前 3900 条源筛查记录和 1 条技术探针已排除；源 V 和历史目标基准均已有曝光。固定 DURA v1 及目标七景对照待完成。

## 交接

保留权重及筛查结果，后续版本须另行固定源训练和筛查范围。
