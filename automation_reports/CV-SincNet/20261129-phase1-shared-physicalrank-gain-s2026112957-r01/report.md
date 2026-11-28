# 物理特征成对排序共同恢复训练

- run_id：`20261129-phase1-shared-physicalrank-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

固定源 U 4096 个 clean／模拟受扰配对，冻结教师对 clean 生成至少 0.95 置信度的伪标签；在输入、R17、实增益、相位对齐融合四路中，对正确／错误分支进行 logistic 成对排序，另加 0.1 倍可靠度 BCE。网络输入包含逐包识别器分数、分支一致性、相对功率、波形差、相关性和归一化频谱差；两侧共同结构、独立权重，1000 步末步冻结，batch 2/16。不读 U 真 TX、源 V 或目标训练数据；此前目标开发面板已曝光。源码 commit `d580b1ce7d4bc387fdfa7775c8ff52734d1d7e7f`，独立审查无 P0/P1，定向测试通过。GPU 0/7 各须至少 8192 MiB，技术停止规则见 experiment.json。

源 U 模拟配对上以 clean 教师伪标签及逐包物理差异训练分支排序。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

发布归档传输 VERIFIED、远端编译 PASS；控制器 885185，LoRa worker 885216/GPU 7，WiSig worker 885217/GPU 0，实际命令、CWD 和 GPU 进程已核实。两侧真实 checkpoint smoke 通过，源训练进行中。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
