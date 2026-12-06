# LoRa R07 信道估计与锚点实增益联合训练

- run_id：`20261128-phase1-lora-r07-action-joint-s2026112929-r01`
- group_id：`phase1-lora-r07-action-anchor-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：SOURCE_SCREEN_SCORED；未达到预登记晋级条件。

## 目的与对照

冻结实增益、R02、R17 先验与 E104，以原生 Full 低城区源 L/U 配对联合训练 R07 信道估计与三方向锚点增益。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
归档传输校验与远端编译通过；控制器 PID 3815056、训练进程 PID 3815068，已核实 GPU、1024 条源配对生成及真实 checkpoint 首步。执行提交 `ad8af6dc94e5bd5937eb9ef8880f9d4e13e383b0`。零增益初始化时 R07 首步梯度来自物理重放项；之后增益更新可使识别与展开路径向 R07 传递梯度。

## 结果与覆盖

使用源 L／U 各 512 条固定 Full 低城区配对，生成耗时 35.54 秒；完成 1500 步、每角色曝光 3000 次，U 伪标签接受 2750 次，训练耗时 990.06 秒，峰值 CUDA 分配 3122750464 字节，新增头 11555 参数。R07 可训练，R02 与 R17 先验冻结；训练未读取 U 真值、V 或目标数据。

固定 RX b200_1 排除先前 1860 包后的 300 包 clean／low urban 预测，再独立 CPU 评分。low urban 直通、LoRa R17、实增益和候选正确数分别为 146、77、189、189；clean 分别为 299、299、300、300。相对实增益改对 1、改错 1，净变化 0，两个半区分别为 −1、+1，配对 bootstrap 95% 区间 [−3, +3] 包；clean 与实增益持平。未通过预登记门槛。

E104 历史选模使用源 V，目标基准已有曝光；固定 DURA v1 的 LoRa 匹配对照与目标七景待完成。

## 交接

保留权重及负结果；后续候选重新固定训练来源和源筛查接收机。
