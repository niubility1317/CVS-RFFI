# wisig 从头训练 DURA 实增益融合

- run_id：`20261129-phase1-wisig-scratchfusion-s2026114777-r01`
- group_id：`phase1-scratch-dura-real-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train all recovery parameters from random/physical initialization and then run the registered seven-view target test.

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

## 启动与测试衔接

N607 训练进程 PID 1755975，GPU 7，源数据首步和组件梯度检查通过；远端传输与编译已验证。固定 3000 步后冻结最终权重。正式七景控制器已提交并等待本训练冻结：[正式测试登记](../20261129-phase1-wisig-scratchformal-s2026114793-r01/report.md)。训练或源损失不代表正式识别结果。

[方法及完整矩阵预登记](../20261129-phase1-scratchfusion-r01/preregistration.md)。
