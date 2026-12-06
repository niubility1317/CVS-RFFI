# LoRa PAMF-Tri 从零 clean 普通 IQ 扰动对照

- run_id：`20261125-phase1-lora-pamf-tri-clean-noise-m3-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

同一全长数据合同与 256 点时频输入，从零进行 32 轮 CE 和 16 轮完整 REPL。普通 IQ 高斯扰动标准差固定为 0.015、0.003、0。本机复验 0.003。整个训练没有星地增强。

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

## 本机发布

本机独立归档代码提交 `b407f3cd7573e476e169a88a93f29803e077030b`。入口依次使用 `tri_clean95 smoke` 与 `tri_clean95 train <local_runtime.json> small_noise`。CUDA 当前可用显存 15039 MiB，原进程保持运行。
