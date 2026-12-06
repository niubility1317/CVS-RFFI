# WiSig direct and fixed DURA v1 formal controls

- run_id：`20261128-phase1-wisig-dura-formal-control-s2026114425-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：七景预测已冻结；随后随完整候选独立评分，结果见下。

## 目的与对照

Freeze direct and fixed Graph/RR DURA v1 predictions on 168000 registered physical packets x seven views with current target-screen recognizer. Hold truth until candidate formal predictions freeze.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

冻结对照已随完整候选完成独立评分，逐场景结果见下；原始预测保留。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 正式对照预测预登记

直通与固定DURA v1 Graph/RR两行，使用本轮目标筛查相同冻结识别器默认头，对168000登记包的clean与六practical生成预测；复用原观测和物理ID，不读取TX真值、不训练、不根据目标统计选择。首选GPU3，命令、commit、CWD、路径和故障停止规则见experiment.json；七景完成后只冻结预测，候选完整预测冻结后统一独立评分。独立审查发现引擎导入顺序问题，修复后真实源U batch128/64定向复核通过，约193 MiB显存。历史固定DURA原F50的完整结果另保留，不混称为本轮识别器配对。

## 预测完成

N607 GPU3 已完成并冻结七景每景168000包直通、固定DURA两行预测；独立检查七个数组形状均为2×168000。每景约62至68秒、batch128，TX真值读取0。远端原件在本run root，冻结清单回存local_artifacts本run的readback；后续候选预测冻结后的独立评分见下。

## 后续独立评分结果

以下结果回填自先前完整候选预测冻结后的独立 truth-last 评分：每景 168,000 个同一物理包，冻结识别器与默认头一致。历史目标测试已曝光。本次正在训练的多场景候选尚未评分。

| 场景 | direct | dura |
|---|---:|---:|
| clean | 86.5387% | 86.6155% |
| practical_high | 80.6155% | 84.3435% |
| practical_mid | 78.1077% | 83.0161% |
| practical_low_suburban | 75.7446% | 81.3220% |
| practical_high_urban | 77.0500% | 83.0494% |
| practical_mid_urban | 62.7958% | 75.7060% |
| practical_low_urban | 51.6048% | 68.8012% |
| six_scene | 70.9864% | 79.3730% |

[独立评分明细](../20261129-phase1-wisig-stagedformal-s2026114857-r01/artifact/readback/scores.json)；[对应候选正式报告](../20261129-phase1-wisig-stagedformal-s2026114857-r01/report.md)。明细含逐接收机、发射机和日期分组，以及候选与各对照的同包纠错和配对区间。
