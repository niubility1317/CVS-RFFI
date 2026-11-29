# 双专家困难包共同恢复正式测试 LoRa 技术补跑

- run_id：`20261129-phase1-shared-jointfailure-formal-s2026112957-r02`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：真实 checkpoint smoke 期间识别器历史依赖导入失败，LoRa 未进入目标预测；WiSig 原 worker 健康继续。

## 目的与对照

本 run 为[原正式矩阵](../20261129-phase1-shared-jointfailure-formal-s2026112957-r01/report.md)的 LoRa 技术补跑。r01 LoRa 的 spawn 信道生成子进程因历史模块搜索路径而导入失败，卡住的 LoRa worker 已精确停止；原 WiSig PID 1005129/GPU 6 健康继续，不停止、不重启。LoRa 改用顺序保持的线程池，并在真实源 U 上检验与原串行信道输出逐值一致；复用 r01 已完整输出的 b200_2 clean 2000 包。原 WiSig worker 退出后验证完成标记，再复用其全量预测。候选权重、输入、七景、五路对照和正式物理样本均不变，详细矩阵见 experiment.json 及[原预登记](E:/codex/home/worktrees/wisig-r69-screen-audit/CVS-RFFI-repo/docs/goals/SHARED_JOINTFAILURE_FORMAL_20261129.md)。LoRa 所有结果与 WiSig 所有结果固定并验证后，才独立连接真值；历史 Full/Main 与本任务小筛查存在曝光，须同时报告全量和排除本任务开发包结果。

代码 `a4e1b72575dcfebc29e3520e86382e7ed1c203f2`，独立审查发现 WiSig 完成标记写入竞争后已修复并通过定向复核；定向测试通过。LoRa 使用 GPU 2 或 5，至少 8192 MiB 可用，其他 owner 进程保持。

LoRa 信道生成 spawn 故障的独立补跑；复用已完成 LoRa clean 与仍运行的原 WiSig 全矩阵。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

归档传输 VERIFIED、远端编译 PASS；控制器 PID 1031710，LoRa worker 1031747。根因为补跑脚本在 `core.bind` 激活历史 W24 路径前提前导入 `w24_joint_pamf`，缓存了当前 release 的 `full_tri_repl_lora`，历史 `tri_clean95` 因缺少 `clean_source_ce` 导入失败。状态 `FAILED`，目标真值未连接，LoRa 无新增预测；独立新根 r03 将恢复 r01 的已验证导入顺序并保留 r01 的 clean、WiSig 结果。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
