# LoRa PAMF-Tri W24 源域带外幅度增强（单种子）

- run_id：`20261125-phase1-lora-pamf-tri-clean-nativeband6db-s2026092702-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

五源诊断的 RTL 80–192 kHz 带外相对功率为 −37.08 dB，另外四台为 −43.64 至 −44.33 dB。只在前 96 轮的有标签包上以各 12.5% 概率施加 0.5× 或 2× 带外幅度，75% 维持原样，80–120 kHz 平滑过渡。E97–112 保持原 REPL。原默认联合头，384 点、8 个 chirp、两端各 24 点，从零训练。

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

N607 GPU2 已开始训练，首轮 675 条 L 样本使用带外增强，U 使用量为 0。真实源域 smoke、归档一致性和远端编译均通过，GitHub 分支与已登记提交一致。独立评分器已启动，等待完整源 V 选模。

## 正式同权重结果

源验证固定 E104 作为冠军。训练 L 2800/2800，完整 V 11769/12000（98.075%），15 台未见接收机独立 clean 评分 28122/30000（93.74%）。每台 2000 包。112 轮日志完整，E1–96 记录实际增强 645–763 包/轮，E97–112 增强数为零，归档编译与 15 份盲预测读回通过。
