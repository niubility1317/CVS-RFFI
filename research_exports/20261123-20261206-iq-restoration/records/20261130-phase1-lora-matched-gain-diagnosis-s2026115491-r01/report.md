# LoRa single- versus dual-source gain on the same RTL4 packets

- run_id：`20261130-phase1-lora-matched-gain-diagnosis-s2026115491-r01`
- group_id：`phase1-matched-restoration-attribution`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Complete the frozen single-source gain observations on the exact already scored RTL4 clean and low-urban panel. Reuse the corresponding frozen dual-source readouts and verify every original real-gain prediction replays.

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

## 独立同包评分

RTL-SDR 4，复用已曝光的 1,200 包和两景，补齐固定单观测版。原实增益锚点重新运行并逐包复现。

| 方法 | 低城区 | clean |
|---|---:|---:|
| 原生实增益 | 64.67% | 91.67% |
| 单源观测融合 | 63.67% | 91.42% |
| 双源观测融合 | 62.33% | 91.42% |

低城区单观测相对双观测改对 80、改错 64，净多 16 包，95% 配对区间 −0.58 至 +3.33 个百分点。相对原实增益，单观测净少 12，双观测净少 28；clean 均净少 3。两模型使用既有配方和各自训练种子，此对比是同接收机相同观测的方案比较。


[独立评分](artifact/readback/diagnosis-score.json) · [执行读回](project:/local_artifacts/20261130-phase1-lora-matched-gain-diagnosis-s2026115491-r01/readback/technical.json)
