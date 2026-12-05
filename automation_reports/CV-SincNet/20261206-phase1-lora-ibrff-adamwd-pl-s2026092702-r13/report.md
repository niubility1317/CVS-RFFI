# LoRa IB-RFF 温和权重衰减

- run_id：`20261206-phase1-lora-ibrff-adamwd-pl-s2026092702-r13`
- group_id：`phase1-lora-ibrff-source-training-fix`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

在 FAN 和两阶段 HSIC 原机制上，为 Adam 增加小幅权重衰减以处理源域过拟合。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

第二阶段冻结第 188 轮：完整源训练 2427/2800（86.68%），源验证 7651/12000（63.76%）；15 个目标接收机 clean 独立 truth-last 评分 17278/30000（57.59%），macro-F1 57.50%。单种子，split lora_rx5_main_v1:392005。

两阶段完整训练 PL 曝光 89600、接受 27106（30.25%）；所选 checkpoint 前累计曝光 47600、接受 13450（28.26%）。训练时 target 和 U 真值读取均为 0。

完整源域结果和评分在 `E:/type10-7/local_artifacts/20261206-phase1-lora-ibrff-adamwd-pl-s2026092702-r13/readout/`。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 源域诊断与调整

完整两阶段各 200 轮日志显示，上一版在源训练上升时源验证趋于停滞：最终完整源 L/V 为 87.86%／63.37%。FAN 未使用批归一化，500 条源样本诊断也排除了训练态／推理态 BN 统计差异。保持 FAN、两阶段 HSIC、PL 与既有学习率日程，仅给 Adam 加 0.0001 权重衰减以检验源域过拟合。

本机真实源 L/U 及星地样本的 32 包第二阶段全接受 PL smoke PASS，峰值显存 34527744 字节；正式阈值为 0.95。15 项相关定向测试与一次独立 P0/P1 审查通过。

## N607 实际运行

发布 commit `5efaf698574c33a3e0851334085d90dee6bfa150`；归档传输 VERIFIED、远端编译 PASS。控制器 PID 3419272，训练 PID 3419580，GPU 6；32 包源数据和全接受 PL smoke PASS，峰值 33724928 字节；实际命令、CWD、GPU 和训练日志增长已核实。独立无窗口评分器 PID 23508。

首次版本检查的 Git 网络连接失败，远端运行／发布目录和归档均不存在；重试使用 Git HTTP/1.1 后发布成功，原失败日志保留。
