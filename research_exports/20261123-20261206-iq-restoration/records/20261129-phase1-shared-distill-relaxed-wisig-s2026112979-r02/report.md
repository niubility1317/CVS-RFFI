# WiSig 双教师蒸馏加载顺序技术替代

- run_id：`20261129-phase1-shared-distill-relaxed-wisig-s2026112979-r02`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：已发布；具体进度以独立进程及状态文件为准。

## 目的与对照

替代 WiSig 首步模块路径错误；保留原 LoRa 健康训练，种子、预算与方法不变。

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

## 已核实运行状态

修复导入顺序后，WiSig 固定 DURA 教师首步通过并训练；其余方法和预算不变。

## 2026-11-30 WiSig 教师来源资格更新

本 WiSig 行使用的 DURA v1 波形教师在历史目标结果公布后被指定为默认版本，未能确认目标指标是否参与指定，现记 CHECKPOINT_PROVENANCE_UNVERIFIED。保留已冻结权重和日志；本行不得进入正式有效结果或晋级。

详情见 n607-project:/wisig-r69-screen-audit/CVS-RFFI-repo/docs/goals/SHARED_WISIG_TEACHER_ELIGIBILITY_20261130.md。
