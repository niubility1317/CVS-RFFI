# LoRa channel/inference overlap and WiSig reuse timing

- run_id：`20261130-phase1-fusion-pipeline-speed-s2026115401-r01`
- group_id：`phase1-training-testing-throughput`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Eight alternating same-GPU timings per variant at frozen source models. LoRa compares serial and overlapped four-process channel rendering and candidate W24 default-head inference on the same 259 authorized source packets, with byte-for-byte IQ and exact prediction parity. WiSig compares fresh vs cached source-only frozen R17 anchor forwards across 15 unchanged U pairs, and candidate-only vs dual candidate/anchor inference on 256 source U packets. No optimizer updates, target signals or TX labels.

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

## WiSig 实测与 LoRa 启动失败

WiSig 在 N607 GPU 2 上各交替测 8 次。训练计前向和反传，预测计冻结实权重恢复及默认头。所有测速使用合法源 IQ。

| 操作 | 原中位耗时（ms） | 加速版（ms） | 加速倍数 |
|---|---:|---:|---:|
| 训练首次访问并写缓存 | 338.61 | 345.16 | 0.98 |
| 训练后续访问时读取缓存 | 316.62 | 249.78 | 1.27 |
| 256 包候选分类 | 486.77 | 232.65 | 2.09 |

缓存核对损失逐值一致，梯度相对 L2 差为 9.82e-07。候选直出与双输出的 256 份候选分类逐包一致，既有冻结对照独立复用。该计时尚未覆盖整个正式矩阵。

LoRa 测速在子进程启动阶段失败。旧归档的导入顺序遮挡当前测速入口。已校验并停止本 run 的失败 LoRa worker，WiSig 产物保留。相同 LoRa 方案在独立 r02 重测。

[WiSig 完整耗时和显存](project:/local_artifacts/20261130-phase1-fusion-pipeline-speed-s2026115401-r01/readback/wisig.json) · [LoRa 启动日志](project:/local_artifacts/20261130-phase1-fusion-pipeline-speed-s2026115401-r01/readback/lora.log)
