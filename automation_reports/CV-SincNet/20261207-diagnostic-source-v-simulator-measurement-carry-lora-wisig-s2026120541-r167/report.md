# 实际扰动固定首解后的观测继承

- run_id：`20261207-diagnostic-source-v-simulator-measurement-carry-lora-wisig-s2026120541-r167`
- group_id：`shared-lora-wisig-simulator-measurement-carry`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

冻结 R158，同一真实扰动首解后，配对析分观测继承和新增扰动。另测已知扰动下的独立物理初解。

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

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 同一个首解上的第二阶段对照

从生成当前合法源受扰观测的同一次仿真读取实际附加扰动。在 R158 物理初值、逐包接收算子和标称噪声下，第一阶段注入该扰动。冻结 R158 权重，复验 R158 物理初值、R165 首解和 R165 原后续读出。

四个读出在这个完全相同的首解上交叉两个开关。第二阶段读取原始观测，或读取首阶段实际采用的减扰后测量。两个观测各自测试求解前是否再写入学习扰动。启用时，增量使用标称预算与本阶段创新 RMS 的较小值。四臂保留同一重投影、时域先验、物理锚点和 CG4 预算。另设独立物理读出，将已扣实际扰动的 IQ 与零剩余名义噪声输入相同已知算子反演，不调用学习头。

两侧各 600 个原生物理包，三景、同观测和同冻结默认头。报告相对首解、第二阶段两个因素及其交互的净纠错、分组、波形量和完整强对照。所有预测冻结后才接入源真值。本诊断不训练、不开目标，仅验证在可控观测误差下是否应保留增量学习。

## 启动核实

VERIFIED。提交 c88cdae8a1d2256270ae51fdf04f37d16371db7a，远端归档核对和编译通过。控制器 PID 1504344。LoRa 预测 PID 1504483（GPU0），WiSig PID 1504482（GPU1）。两侧无查询真实权重 smoke 均通过，WiSig Clean 已完成 600 包预测。独立评分等待全部冻结。

## 冻结写出失败

FAILED。两侧各三景的判决数组已写入，但 R165 锚点对照中的局部变量遮蔽了冻结证明生成函数，导致两侧 prediction.json 均未生成。控制器未启动评分。原目录及数组保留，正式目标读取为零。[R168 独立恢复](../20261207-diagnostic-source-v-simulator-measurement-carry-recovery-lora-wisig-s2026120541-r168/report.md) 重新冻结同一矩阵。
