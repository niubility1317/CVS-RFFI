# 共享无新增噪声接收波形与双向 DURA 源域验证

- run_id：`20261206-phase1-shared-receive-waveform-lora-wisig-s2026120541-r02`
- group_id：`phase1-shared-receive-waveform`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

同一原生结构分别在 LoRa 与 WiSig 源 U 从零训练，比较同预算单向、双向、双向加受限算子细化。源 V 冻结后执行增益、噪声、算子和延迟的同包干预。双侧通过才扩为三种子目标七景。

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

## 发布与坐标核验

N607 **VERIFIED**。执行提交 `5fbebfed8186d4d35428f87d66860a04cd35badb` 已与上游分支独立读回一致。归档传输、远端编译、两侧真实默认识别头无查询冒烟均通过。控制器 PID 562161，实际工作目录为登记的发布目录。六条训练已分别启动，LoRa 的 PID／GPU 为 563064／7、563063／3、563062／2，WiSig 为 562700／1、562699／6、562698／0。GPU 显存占用和实际训练日志均已读回。初次 r01 的两条准备日志保留，r02 固定同一数据和科学配置。

独立 P1 审查发现，按观测旋转地面参考会使真算子替换同时改变坐标。实现统一以同一未旋转的地面 IQ 为监督，并以定向回归核实。其余结构改动与晋级规则见 [设计溯源](../../../docs/goals/SHARED_RECEIVE_WAVEFORM_20261206.md)。

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 训练完成与预测故障

六条训练已按每条 1,280 步预算冻结，训练和冒烟均 **VERIFIED**。r02 源域预测 **FAILED**，两侧产生相同的 `RuntimeError: Could not infer dtype of numpy.int64`。位置为 PyTorch 2.1 索引源 V 诊断子集。原控制器已退出，r02 未评分且目标读取数为 0。复用原权重的后续预测与评分见 [r03 报告](../20261206-phase1-shared-receive-waveform-lora-wisig-s2026120541-r03/report.md)。
