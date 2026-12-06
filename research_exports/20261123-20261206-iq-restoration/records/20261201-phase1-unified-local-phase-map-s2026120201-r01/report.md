# Shared native MAP in a local phase frame

- run_id：`20261201-phase1-unified-local-phase-map-s2026120201-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fit the usual first MAP prior and real positive gain with an eight-block estimated phase field in both branch-reference and waveform increment paths. Compare the trained weights with their packet-global readout and the exact archived standard predictions on the previously exposed original development panel.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 独立两景结果

两侧全部预测冻结后完成独立评分。LoRa 评估 `rtl_7` 的 600 个已登记开发包。WiSig 先冻结 cross_both 的 5,200 个盲包预测，评分取 `8-8` 的 600 个登记位置。这两个开发面板此前均已曝光。

| 数据集与对照 | 视图 | 局部相位正确数／对照 | 改对 | 改错 | 净变化 | 配对 95% 区间（包） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LoRa 实增益 | Clean | 579／579 | 0 | 0 | 0 | [0, 0] |
| LoRa 实增益 | 低城区 | 363／372 | 33 | 42 | −9 | [−26, +8] |
| WiSig DURA v1.0 | Clean | 496／498 | 1 | 3 | −2 | [−6, +2] |
| WiSig DURA v1.0 | 低城区 | 436／468 | 44 | 76 | −32 | [−54, −9] |

两个数据集均未通过低城区双半区各净增 3 包的门槛。在同一套权重上，局部相位相对整包相位在 LoRa 低城区各改对、改错 36 包。WiSig 两种相位路径在这两景的正确性逐包一致。局部相位候选止于本轮已登记开发面板。

[LoRa 独立评分](artifact/score/lora/scores.json) · [WiSig 独立评分](artifact/score/wisig/scores.json)
