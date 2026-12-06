# 源教师成对排序共同恢复训练

- run_id：`20261129-phase1-shared-pairrank-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：两侧源训练和目标筛查完成，候选未通过。

## 目的与对照

固定源 U 模拟 clean／受扰配对 4096 个，clean 冻结教师 0.95 置信度伪标签；对四路中正确与错误的有序分支对使用 logistic 排序损失，外加 0.1 倍独立可靠度 BCE。共同结构、两数据集独立权重，末步固定 1000 步，batch 分别 2/16。R17、实增益专家和教师均按数据契约独立冻结；不读取 U 真 TX、源 V、目标数据或统计。先前研发目标结果已曝光。代码 `1ed996daae1239b87f9367f20c68634e53d9f2f0`，独立审查无 P0/P1，定向测试通过；N607 GPU 0/7 各需至少 8192 MiB，失败停止规则见 experiment.json。

源 U 模拟配对中以 clean 教师伪标签排序正确／错误恢复分支。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

发布归档传输 VERIFIED、远端编译 PASS；控制器 855949，LoRa worker 856040/GPU 7，WiSig worker 856041/GPU 0，命令、CWD 和 GPU 进程已核实。两侧真实 checkpoint smoke 通过、训练完成。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

两侧源 U 训练各 1000 步并冻结，目标筛查均未通过，详见[筛查报告](../20261129-phase1-shared-pairrank-target-pilot-s2026112957-r01/report.md)。LoRa/WiSig 教师分别为 W24 E104 与 Tri-SIG-TIME SSL F0 默认头；训练曝光 2000/16000 包，0.95 阈值伪标签接受 1851/15434 次，另含 16 包真实权重 smoke；教师样本前向 10080/80080 次。无 U 真 TX、源 V 或目标训练读取。

同构排序网络各 321 参数，冻结 R17、实增益专家及识别器成本另计；源训练耗时 551.39/187.96 秒，峰值 CUDA 分配 297,218,560/57,982,976 字节。LoRa 与 WiSig 分别采用 8192、256 点输入和独立权重。固定权重在远端 `runs/20261129-phase1-shared-pairrank-gain-s2026112957-r01/{lora,wisig}/gain.pt`，来源与末步记录在同目录 `fit.json`。

## 交接

固定版本及目标负结果保留；源域训练损失只作参考。
