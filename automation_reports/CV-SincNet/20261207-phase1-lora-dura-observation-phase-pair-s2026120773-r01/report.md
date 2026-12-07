# LoRa DURA 同信道双噪声相位一致性

- run_id：`20261207-phase1-lora-dura-observation-phase-pair-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

同一来源、同一接收作用和 AGC 下重抽独立添加噪声。两视图经过同一相干缓变相位残差，各自计算复数波形误差，在共用物理尺度计算到同一静音方向的中心相位误差及两视图相位一致性。保持原静音参考监督，推理只使用一个当前接收 IQ。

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

## 独立评分结果

保持相干缓变相位头和 640 步。在合法源 U 对同一接收作用固定同一无新增噪声参考和 AGC，重抽一个独立噪声视图，换算到同尺度后比较中心相位。第二视图只用于训练。真实冒烟核对主观测完全复现，第二视图确实不同。

| 冻结路线 | 源 Clean / 300 | 源六景 / 1800 | 源低城区 / 300 | 目标 Clean / 480 | 目标六景 / 2880 | 目标低城区 / 480 |
|---|---:|---:|---:|---:|---:|---:|
| 同包直通 | 297 | 1394 | 150 | 457 | 2139 | 228 |
| 双噪声相位，仅扣噪 | 296 | 1392 | 151 | 457 | 2145 | 233 |
| 双噪声相位，原有界 DURA | 296 | 1394 | 155 | 457 | 2145 | 231 |
| 双噪声相位，原生相位锚定 | 296 | 1393 | 152 | 457 | 2146 | 231 |
| 单视图相干，原生相位锚定 | 296 | 1396 | 153 | 457 | 2143 | 230 |
| 精准扣噪对照 | 297 | 1714 | 270 | 457 | 2623 | 410 |

原生相位锚定相对目标直通六景净增 7（95% 同包区间 -15 至 +29），低城区净增 3（区间 -9 至 +15），Clean 完全一致。仅扣噪与相位锚定的六景差值 +1（区间 -6 至 +7），无稳定增益。六景距离精准扣噪 477 次，低城区距离 179 包。

VERIFIED：同一 15 台未见接收机各 32 包，目标七景直通决策与 R168 逐包一致。独立官方真值评分见 `local_artifacts/20261207-phase1-lora-dura-observation-phase-pair-s2026120773-r01/readback/target-scores.json`，源评分见 `local_artifacts/20261207-phase1-lora-dura-observation-phase-pair-s2026120773-r01/readback/source-scores.json`。
