# LoRa RIEI 温和加强 Adam 权重衰减

- run_id：`20261206-phase1-lora-riei-adamwd5e4-pl-s2026092702-r15`
- group_id：`phase1-lora-riei-source-training-fix`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

基于源训练与验证差距，对照原 100 轮配方，仅将两个 Adam 优化器权重衰减由 0.0001 调为 0.0005。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

冻结第 92 轮：完整源训练 1843/2800（65.82%），源验证 6813/12000（56.78%）；15 个目标接收机 clean 独立 truth-last 评分 15614/30000（52.05%），macro-F1 50.94%。单种子，split lora_rx5_main_v1:392005。

完整训练 PL 曝光 44800、接受 2698（6.02%）；所选 checkpoint 前曝光 22400、接受 1243（5.55%）。训练时 target 和 U 真值读取均为 0。相较 100 轮父配方的完整源 L/V 75.61%/60.53%，本候选两项均下降。

完整源域结果和评分在 `E:/type10-7/local_artifacts/20261206-phase1-lora-riei-adamwd5e4-pl-s2026092702-r15/readout/`。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 源域依据与本次调整

相同数据划分下，100 轮父配方完整源训练／验证为 75.61%／60.53%；200 轮余弦候选为 91.25%／55.68%，源域差距扩大。本行与 100 轮父配方匹配，两个 Adam 的权重衰减由 0.0001 调为 0.0005，保持网络、CE／互信息／熵交替机制、PL0.95／权重1、星地增强、种子、预算与数据划分。依据源域训练和验证曲线确定配方；历史目标结果已暴露。

本机真实源 L/U 和星地数据 32 包全接受 PL smoke PASS，峰值显存 315427840 字节；正式阈值为 0.95。8 项定向测试通过。独立 P0/P1 审查通过，逐键核对仅权重衰减改变。

## N607 实际运行

发布 commit `9474b4a21ab15b4d1d2ef4f935e9454607aa9829`；归档传输 VERIFIED，远端编译及真实源数据 smoke PASS。GPU0 控制器 PID 3458348、训练 PID 3458511，日志已增长；远端训练配置确认权重衰减 0.0005。独立隐藏后台评分 PID 30032。
