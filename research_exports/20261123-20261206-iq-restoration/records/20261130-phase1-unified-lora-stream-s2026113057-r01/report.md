# LoRa 流式预测源域测速

- run_id：`20261130-phase1-unified-lora-stream-s2026113057-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Compare staged channel simulation and inference with overlapping execution.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

GPU 0 使用 LoRa 反馈版冻结恢复器和原冻结识别头，在固定顺序的 192 个合法源 U 包上模拟 Low urban。两条路径沿用每批 4 包、4 个信道线程和 FP32，按原流程、流式、流式、原流程的顺序交替测量。各次分类判决逐包一致，真值和目标读取计数为 0。

| 执行方式 | 第一次 | 第二次 | 中位数 |
| --- | ---: | ---: | ---: |
| 先完成仿真再推理 | 14.79 秒 | 14.86 秒 | 14.82 秒 |
| 仿真与推理重叠 | 14.84 秒 | 15.38 秒 | 15.11 秒 |

本次源域测时中，流式路径耗时增加 1.9%。因此撤回流式预测改动，保留诊断提交、不可变发布和本报告。正式 r02 继续使用其原冻结发布。

[独立完成读回](artifact/readback.json)
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
