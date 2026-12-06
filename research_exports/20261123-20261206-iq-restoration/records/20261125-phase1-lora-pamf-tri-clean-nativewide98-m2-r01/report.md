# LoRa PAMF-Tri 每端 16／24 个原生样点的单种子对照

- run_id：`20261125-phase1-lora-pamf-tri-clean-nativewide98-m2-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

固定原分割和原默认联合头，比较每 chirp 两端各 16 或 24 个 1 MHz 原生样点。384×8 主输入、训练配方和物理样本相同。源验证排序后，最多一个达到门槛的冠军做 clean truth-last。源相位匹配率 W16 为 6303/12000，最弱源 RX 为 48.00%；W24 为 6438/12000，五源域合计最高。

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

## 正式发布读回

N607 两种宽度运行 VERIFIED。Git 上游与本地提交一致，远端归档传输与编译通过。GPU3 训练每端 16 点，GPU2 训练每端 24 点。真实源域 smoke 两行通过，独立核实 worker 的 PID、CWD、命令行和训练日志增长。评分器等待唯一源域冠军达到预登记门槛后生成的 clean 盲预测。

## 正式同权重读数

每端 16 点在第 112 轮冻结，源 V 为 11772/12000。每端 24 点在第 108 轮冻结，源 V 为 11781/12000，按预登记源规则赢得唯一正式 clean 测试资格。该权重源 L 2800/2800，实际完成 96 轮监督与 16 轮 REPL，U 接受 20497/22528，训练目标读取、U 真值读取和星地批次均为零。独立评分通过，clean 正确 28146/30000，准确率 93.82%，macro-F1 93.8243%。比每端 12 点版多 8 包，距 95% 缺 354 包。
