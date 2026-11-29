# 困难包共同恢复正式测试独立评分

- run_id：`20261129-phase1-shared-jointfailure-formal-score-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

独立 CPU truth-last 评分：[正式预测 r03](../20261129-phase1-shared-jointfailure-formal-s2026112957-r03/report.md) 的 LoRa 15×2000 包与 WiSig Main 168000 包，七景五路全部冻结并验证覆盖后，分别在本机连接 LoRa 官方真值、N607 连接 WiSig 真值。预先固定逐场景／RX／TX／可用日期和同包改对、改错、净变化，1000 次按接收机分层、跨视图共享物理包的配对 bootstrap；六景等权、低城区和 clean 分别比较同数据集最高可用对照。报告全量与排除本任务已曝光开发包的子集，历史 Full/Main 与 WiSig 真值文件的曝光仍需披露；LoRa 原固定 WiSig DURA checkpoint 不跨契约使用，LoRa R69 为独立训练适配。代码 `fcd2675150e243bfcc576e3d4743fc98a5ebb716`；未全部冻结或有缺项时评分器拒绝读取真值，故障不覆盖预测。

等待两数据集七景五路预测全部冻结，再分别在 N607 CPU 和本地 CPU 连接各自真值评分。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

评分 release 单归档传输 VERIFIED、远端编译 PASS。WiSig CPU 接力 PID 1070720、本机 LoRa CPU 接力 PID 14020 均已核实存在，状态均为 `WAIT_ALL_FORMAL_PREDICTIONS`、`truth_read=false`。本机使用已验证的同一 release 归档在独立目录加载评分代码，正式预测冻结后才复制矩阵并打开官方 LoRa 真值；WiSig 同样在双数据集矩阵冻结后才打开真值。任一预测失败或缺项将停止对应评分并保留证据。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
