# 双教师蒸馏恢复正式独立评分

- run_id：`20261129-phase1-shared-distill-relaxed-formal-score-s2026112979-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：已发布；具体进度以独立进程及状态文件为准。

## 目的与对照

两侧源训练权重固定后七景预测，全部预测完成后独立真值评分。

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

WiSig 远程 CPU 与 LoRa 本地 CPU 评分进程已启动，等待两侧完整预测冻结后才连接真值。

## 2026-11-30 WiSig 教师来源资格更新

WiSig 教师来源资格未核实，WiSig N607 等待评分进程已在读取真值前精确停止；LoRa 本地独立评分等待器继续。不得将该 WiSig 行作有效验收。

详情见 n607-project:/wisig-r69-screen-audit/CVS-RFFI-repo/docs/goals/SHARED_WISIG_TEACHER_ELIGIBILITY_20261130.md。
