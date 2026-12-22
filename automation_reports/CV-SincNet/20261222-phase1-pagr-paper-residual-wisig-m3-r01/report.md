# WiSig 论文原始 residual 缓存全量配对评测

- run_id：`20261222-phase1-pagr-paper-residual-wisig-m3-r01`
- group_id：`pagr-net-paper-main-20261222`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

原始主表输入为 residual/post_sync/noeq，三种子 E50 原始模型配同一 BAG42。保留已完成的 full/post_sync/noeq 为独立对照。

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

## RUNNING

N607 VERIFIED。已核实原论文 residual 输入的两组视图路径和 288000×2×256 底层存储。代码 1af076ded，控制器 1287832，GPU 0 子进程 1287841。已核对传输、编译、PID、目录、命令、显卡和日志增长。三个 E50 识别器及原 BAG42 均通过源端检查，已进入原稿全量测试。

## ANALYZED

原稿条件七景复测已完成。两组样本的全部 42 项直通结果与原 R69 逐包预测一致。跨接收机直通 71.1649%，恢复后 79.2369%，比 DURA-LU 低 0.6677 个百分点。跨接收机及日期组 68.8083% 至 75.4930%。见[配对结果](paired_report.md)。
