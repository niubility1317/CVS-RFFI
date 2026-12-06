# LORA complex phase average

- run_id：`20261130-phase1-lora-phase-average-s2026115225-r01`
- group_id：`phase1-complex-phase-average-physical-recovery`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（预测冻结及独立评分已完成）

## 目的与对照

Use the same frozen anchor and trained physical model. Rotate observed IQ and anchor together by 0, 90, 180, and 270 degrees, get learned real-gain corrections for each, rotate them back, and average the complex corrections. The direct single-orientation parent and matched controls are evaluated on the same packets. No new fit.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

RTL-7 的两景目标推理和独立评分已完成。低城区相对实增益未通过，本版未启动七景全量测试。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 目标筛查与独立评分

lora rtl_7 的 1,200 个同包配对，历史完整基准已有曝光。未通过筛查，未启动七景正式测试。

| 方法 | 低城区 | Clean |
|---|---:|---:|
| 四相复修正平均 | 61.25% | 97.92% |
| 输入直通 | 49.08% | 95.67% |
| DURA | 48.50% | 95.67% |
| 实增益 | 63.42% | 96.33% |
| 冻结锚点 | 63.42% | 96.33% |
| 单相位原版 | 59.33% | 96.00% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 95% 配对区间（百分点） | Clean 净变化 |
|---|---:|---:|---:|---|---|---:|
| 输入直通 | 257 | 111 | +146 | [73, 73] | +9.08 至 +15.17 | +27 |
| DURA | 264 | 111 | +153 | [82, 71] | +9.66 至 +15.83 | +27 |
| 实增益 | 53 | 79 | -26 | [-13, -13] | -4.08 至 -0.25 | +19 |
| 冻结锚点 | 53 | 79 | -26 | [-13, -13] | -4.08 至 -0.25 | +19 |
| 单相位原版 | 77 | 54 | +23 | [13, 10] | +0.08 至 +3.67 | +23 |

四相平均的实际修正 RMS，低城区平均占上限 90.96%，clean 占 22.33%。使用已有源冻结权重，本组无新增训练。

[独立评分](artifact/readback/screen-score.json) · [盲样本](project:/local_artifacts/20261130-phase1-lora-phase-average-s2026115225-r01/readback/panel.json)
