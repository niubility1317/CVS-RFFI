# LoRa PAMF 第 18 版增加星地增强的配对三种子对照

- run_id：`20261213-phase1-lora-pamf18-sat-m3-r01`
- group_id：`pamf18-lora-satellite`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

保持六段输入、网络、预算、种子与 REPL 配方，只增加同包源 L 星地视图 CE。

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

## 发布前登记

代码 8a434a163727b9f26a36433ee19a53bef8f3bd15，训练进程从零初始化，冻结 E100/104/108/112 中源验证正确数最高、NLL 最低的一份。复用同一批 L 的固定两次全长增强，各轮交替；前 96 轮拼接，后 16 轮加入监督损失后再做梯度投影。额外 CE 权重 0.68，标签平滑 0.01。保持其余设置。GPU 选择、命令、路径及技术停止规则见 experiment.json。独立 P0/P1 及协议负测通过。

## FAILED

三行首轮写日志缺少 json 导入，所有本轮进程均已退出，无模型结果，未访问目标。保留失败输出，替代编号 20261213-phase1-lora-pamf18-sat-m3-r02。
