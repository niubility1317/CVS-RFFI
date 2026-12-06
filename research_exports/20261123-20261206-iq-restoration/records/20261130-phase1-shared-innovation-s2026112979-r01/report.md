# Shared source-U real innovation DURA

- run_id：`20261130-phase1-shared-innovation-s2026112979-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Same source-teacher training, packet relaxation and MAP; bounded real spectral gain applied to observed-minus-estimate innovation.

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

## 2026-11-30 WiSig 教师来源资格更新

WiSig 行所用 DURA v1 波形教师资格未核实，按预登记来源异常停止条件停止 WiSig worker 并保留日志；LoRa 行继续。源选择 R17 教师替代 run 为 20261130-phase1-shared-innovation-wisig-r17-s2026112979-r02。

详情见 n607-project:/wisig-r69-screen-audit/CVS-RFFI-repo/docs/goals/SHARED_WISIG_TEACHER_ELIGIBILITY_20261130.md。
