# LoRa 同包同窗口同剂量反事实

- run_id：`20261210-diagnostic-lora-dose-direction-s2026121111-r01`
- group_id：`evidence-conditioned-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

固定原正式原生实增益与已冻结识别头，在既有600源V包交叉四方向和三剂量。所有方向匹配同一包、同一时间窗与规定RMS。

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


## 同包同窗口诊断

共同支持覆盖 3250/3600 个包×景。固定原方向由 3% 降到 0.3% 净多 61 条（配对 95% 区间 +1.153 至 +2.618 个百分点）。固定 3% 剂量换纯幅度方向净多 38 条（+0.367 至 +2.015）。在 0.3% 档位换纯幅度方向只多 1 条，区间跨零。整体反向在 3% 下少 4 条。大剂量原方向对主基线造成 120 条对变错，缩量单独救回 18，换方向单独救回 4，两个干预分别都能救回 92，两个都无效 6。降量并换纯幅度能救回 118 条，仍需核对同时引入的新错误。对照原生实增益在共同支持上正确 2750 条，固定 1% 的纯幅度方向正确 2754 条。
[完整评分](E:/type10-7/local_artifacts/20261210-diagnostic-lora-dose-direction-s2026121111-r01/score.json)。
