# 共享相位跟踪、整包实增益与 DURA 物理求解完整融合

- run_id：`20261128-phase1-shared-fullfusion-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

组合逐包相位跟踪、整包逐频实增益和 DURA 两步物理求解，在各自合法源 U 独立训练。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 发布 VERIFIED：代码 `eb69ddaa2fc2e224c1012d53160f88012f05070f`，单归档传输校验及远端编译通过。控制器 4176033、LoRa worker 4176047/GPU 2、WiSig worker 4176048/GPU 3；两侧真实 checkpoint 源 U smoke 验证了相位、实增益和末先验梯度。独立 P0/P1 审查未发现阻断问题，相关测试 7 项通过。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
状态 RUNNING。训练只用各数据集合法源 U 及冻结教师，目标测试数据不进入训练、阈值拟合或权重选择；按固定 1000 步冻结。源 V 为参考，另已预登记排除前两轮预测样本的目标小规模测试；历史 WiSig 真值及目标结果已曝光，报告须披露。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
