# LoRa DRIFT 原分离公式源域调权单种子 PL

- run_id：`20261205-phase1-lora-drift-raw-balanced-pl-s2026092702-r06`
- group_id：`phase1-lora-drift-paper-separation`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

依据原公式版本的源 L/V 与损失分量，调整分离项权重以减轻训练失衡；保留 DRIFT 原始损失公式和其他核心项。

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

## 方法与调权依据

本行保留未经归一化和截断的 DRIFT 负平方欧氏距离、GRL 和接收机中心约束，将分离项系数由 0.02 调至 0.0002；此值来自源域损失尺度诊断，是调权移植版，原论文系数的 r05 保持独立。r05 第 14 轮源 L／V 为 50／500、56／500，分离项均值 −88.51，TX CE 2.31；损失标量大小不能单独证明梯度贡献。其余输入、模型种子、100 轮、源端星地 CE／PL 与 r05 一致。目标划分此前已暴露，报告保留该背景。

本机实际源 L/U 和星地样本的 32 包 GPU 检查通过；临时令 32 条 U 全接受以覆盖 PL 分支，正式阈值保持 0.95，checkpoint 更新与回读通过。定向验证 11 项及一次独立 P0/P1 审查通过；N607 实际结果待核实。

## 远端实际运行（2026-12-05）

发布提交 `4e141d994eba50806a5f2883bf2e56e660e626f4`，本地 HEAD 与远端分支一致；单次归档传输 VERIFIED、远端编译 PASS。N607 控制器 PID 3331915，训练 PID 3332619，GPU 3；实际 CWD、命令和日志增长已读回。远端源域 32 包全接受 PL smoke PASS，峰值显存 118746112 字节。独立本机无窗口评分器 PID 34908。

## 原公式调权版冻结评分

源域选第 99 轮，完整源 L 1216／2800（43.43%）、源 V 4615／12000（38.46%）；冻结 30000 个目标 clean 包后独立评分，正确 11859 条，准确率 **39.53%**，Macro-F1 **36.53%**。所选 checkpoint 的 PL 接受／曝光为 0／42000，完整训练为 0／44800，当前阈值下 PL 未实际提供训练样本。源域置信度诊断保存在 `local_artifacts/20261205-phase1-lora-drift-raw-pl060-e200-s2026092702-r09/source_confidence_diagnostic.json`。
