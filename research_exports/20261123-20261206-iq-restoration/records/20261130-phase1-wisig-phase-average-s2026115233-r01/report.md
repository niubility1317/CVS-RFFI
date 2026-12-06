# WISIG complex phase average

- run_id：`20261130-phase1-wisig-phase-average-s2026115233-r01`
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

接收机索引 5 的两景目标推理和独立评分已完成，达到晋级门槛。该权重和规则随后完成七景正式测试。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 目标筛查与独立评分

wisig index-5 的 1,200 个同包配对，历史完整基准已有曝光。通过筛查，完整正式测试待进行。

| 方法 | 低城区 | Clean |
|---|---:|---:|
| 四相复修正平均 | 72.58% | 93.58% |
| 输入直通 | 55.33% | 93.67% |
| DURA | 70.58% | 93.75% |
| 实增益 | 49.17% | 93.58% |
| 冻结锚点 | 72.42% | 93.67% |
| 单相位原版 | 73.00% | 93.75% |

| 对照 | 低城区改对 | 改错 | 净变化 | 两半净变化 | 95% 配对区间（百分点） | Clean 净变化 |
|---|---:|---:|---:|---|---|---:|
| 输入直通 | 327 | 120 | +207 | [97, 110] | +13.83 至 +20.59 | -1 |
| DURA | 109 | 85 | +24 | [6, 18] | -0.33 至 +4.42 | -2 |
| 实增益 | 390 | 109 | +281 | [133, 148] | +20.00 至 +26.83 | +0 |
| 冻结锚点 | 22 | 20 | +2 | [3, -1] | -0.92 至 +1.25 | -1 |
| 单相位原版 | 32 | 37 | -5 | [1, -6] | -1.83 至 +0.92 | -2 |

四相平均的实际修正 RMS，低城区平均占上限 57.81%，clean 占 38.67%。使用已有源冻结权重，本组无新增训练。

[独立评分](artifact/readback/screen-score.json) · [盲样本](project:/local_artifacts/20261130-phase1-wisig-phase-average-s2026115233-r01/readback/panel.json)
