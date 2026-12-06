# LoRa DRIFT 接收机分类权重对照

- run_id：`20261206-phase1-lora-drift-rxce05-pl025-s2026092702-r16`
- group_id：`phase1-lora-drift-source-training-fix`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

保留 DRIFT 全部原生损失，以源域梯度检查为依据，将接收机分类 CE 权重由 1 调为 0.5。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

冻结第 189 轮：完整源训练 1674/2800（59.79%），源验证 5878/12000（48.98%）；15 个目标接收机 clean 独立 truth-last 评分 15173/30000（50.58%），macro-F1 48.55%。单种子，split lora_rx5_main_v1:392005。

完整训练 PL 曝光 44800、接受 17621（39.33%）；所选 checkpoint 前曝光 14000、接受 5418（38.70%）。训练时 target 和 U 真值读取均为 0。

该行前期接收机 CE 接近五类随机水平，所选第 189 轮的训练批次接收机 CE 均值约 1.24，低于随机的 ln(5)≈1.61；该值是训练批次损失，不是完整集接收机准确率。源训练率仍偏低。完整源域结果和评分在 `project:/local_artifacts/20261206-phase1-lora-drift-rxce05-pl025-s2026092702-r16/readout/`。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 源域依据与配方

两组 DRIFT 完整源训练／验证分别为 59.64%／46.84% 和 56.39%／48.33%。在先前 r09 的 4 个源 L/U 批次中，编码器的身份 CE 梯度范数均值为 15.48，接收机 CE 为 14.96，其中两批方向余弦为负；该小样本结果只作为候选依据。

本行与 r12 匹配，仅将接收机 CE 系数从 1 调至 0.5；保留接收机分支、身份 CE、对抗 GRL、接收机中心约束和原始分离损失，PL0.6／权重0.25 与星地增强不变。历史目标结果已暴露，配方由源域诊断决定。

本机真实源 L/U 与星地数据的 32 包全接受 PL smoke PASS，峰值显存 121082880 字节；正式阈值 0.6。10 项定向检查通过。独立 P0/P1 审查通过；预登记 PL 摘要已修正并针对性复核。

## N607 实际运行

发布 commit `76582eb1e8927584aa5ec992144a3fc6ee82276c`；归档传输 VERIFIED，远端编译和真实源数据 smoke PASS。GPU4 控制器 PID 3472215、训练 PID 3472358；远端配置确认接收机 CE 0.5、PL 权重 0.25，日志已增长。独立隐藏后台评分 PID 4680。首次发布因 GitHub 网络连接失败，核实远端 run、release 与归档均不存在后重试成功。

## 冻结权重源域逐设备诊断

同一划分的完整源训练集每个 TX 各 280 包。原接收机 CE 权重 1 的 r12 在 TX31–TX34 的准确率分别为 12.14%、18.57%、17.14%、26.79%；权重 0.5 的 r16 分别为 38.93%、35.71%、14.64%、24.29%。训练率偏低集中在这些 TX。

接收机分支在完整源训练集上的准确率，r12 为 1752/2800（62.57%），r16 为 1243/2800（44.39%）；源验证分别为 5205/12000（43.38%）和 4236/12000（35.30%）。减小接收机 CE 权重同时削弱了该分支，r16 保留为诊断性对照。结果和可执行诊断脚本见 `project:/local_artifacts/lora_source_training_diagnostic_20261206/drift_source_by_tx_rx.jsonl` 与同目录 `.py`；只读源 L/V，未更新模型。
