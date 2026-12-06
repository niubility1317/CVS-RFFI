# LoRa source-guided listwise three-restorer packet gate

- run_id：`20261128-phase1-lora-listwise-gate-s2026114033-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train source-guided listwise LoRa packet routing using source L labels and E104 U clean pseudo-labels; three frozen branches; per-sample soft target softmax(-CE/0.5).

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

## 预登记与启动

假设：用源 L 真值及源 U clean 置信度至少 0.95 的 E104 伪标签，将三分支识别 CE 的 softmax(−CE/0.5) 作为排序目标，利用更多合法源样本学习分支路由。固定 200 L、9000 U、1500 更新；排除两个直接父模型源训练 ID，不读 U 真值、V 或目标；低于 128 条有效源样本或出现非有限值则停止。真实冻结权重源 L/U 小批独立审查及梯度通过，正式停止门槛保留。N607 GPU5 dispatcher 659783、worker 659816，源码 commit ad73202，archive 对照和远端 compile 已验证。目标在另行预登记的固定开发面板，以独立真值评分判断。
