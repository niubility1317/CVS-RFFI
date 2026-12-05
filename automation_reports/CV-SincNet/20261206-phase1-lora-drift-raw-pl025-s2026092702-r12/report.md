# LoRa DRIFT 原公式 PL 权重平衡

- run_id：`20261206-phase1-lora-drift-raw-pl025-s2026092702-r12`
- group_id：`phase1-lora-drift-source-training-fix`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

维持原始特征分离和普通 PL，根据源域梯度量级降低 PL 权重。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

冻结第 195 轮：完整源训练 1670/2800（59.64%），源验证 5621/12000（46.84%）；全部 15 个目标接收机 clean 预测独立 truth-last 评分 14420/30000（48.07%），macro-F1 45.03%。单种子，split lora_rx5_main_v1:392005。

完整训练 PL 共曝光 44800，接受 17295（38.60%）；所选 checkpoint 前曝光 30800，接受 11690（37.95%）。训练时 target 和 U 真值读取均为 0。

源域结果和评分保存在 `E:/type10-7/local_artifacts/20261206-phase1-lora-drift-raw-pl025-s2026092702-r12/readout/`。该版源训练率仍偏低，保留原样，并等待预先登记的学习率对照完成。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 源域诊断与调整

在已冻结 r09 源域 checkpoint 上，对 4 个源 L/U 批次检查编码器梯度：PL 梯度范数有 3 次超过 TX CE，四批均值分别为 22.70 与 15.48，且其中 3 次梯度余弦为负。该结论只描述 4 批诊断，不能外推为完整训练均值。为避免添加的 PL 压过原目标，本行将普通 PL 权重从 1 降为 0.25；阈值 0.6、原始负平方距离分离项及其 0.0002 权重、其他 DRIFT 机制、星地增强与 200 轮预算保持。

本机真实源 L/U 及星地样本的 32 包全接受 PL smoke PASS，峰值显存 121082368 字节；正式阈值为 0.6。15 项相关定向测试与一次独立 P0/P1 审查通过。

## N607 实际运行

发布 commit `5efaf698574c33a3e0851334085d90dee6bfa150`；归档传输 VERIFIED、远端编译 PASS。控制器 PID 3419293，训练 PID 3419581，GPU 4；32 包源数据和全接受 PL smoke PASS，峰值 118746112 字节；实际命令、CWD、GPU 和训练日志增长已核实。独立无窗口评分器 PID 6816。

首次版本检查的 Git 网络连接失败，远端运行／发布目录和归档均不存在；重试使用 Git HTTP/1.1 后发布成功，原失败日志保留。

## 登记文字更正

2026-12-06：登记 permissions 摘要原误写 PL 权重为 1；该行预登记预算与远端 resolved config 均为阈值 0.6、权重 0.25。现更正摘要文字，实际训练配置和产物未更改。

## 冻结权重源域逐设备诊断

同一划分的完整源训练集每个 TX 各 280 包。原接收机 CE 权重 1 的 r12 在 TX31–TX34 的准确率分别为 12.14%、18.57%、17.14%、26.79%；权重 0.5 的 r16 分别为 38.93%、35.71%、14.64%、24.29%。训练率偏低集中在这些 TX。

接收机分支在完整源训练集上的准确率，r12 为 1752/2800（62.57%），r16 为 1243/2800（44.39%）；源验证分别为 5205/12000（43.38%）和 4236/12000（35.30%）。减小接收机 CE 权重同时削弱了该分支，r16 保留为诊断性对照。结果和可执行诊断脚本见 `E:/type10-7/local_artifacts/lora_source_training_diagnostic_20261206/drift_source_by_tx_rx.jsonl` 与同目录 `.py`；只读源 L/V，未更新模型。
