# LoRa 原生 Full 信道生成提速

- run_id：`20261130-phase1-lora-full-channel-throughput-s2026115579-r01`
- group_id：`phase1-lora-full-channel-exact-throughput`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：已完成测速与归档回放校验。

## 目的与对照

原有冻结模型与识别头，原样回放固定实际 RTL-SDR 8 的 800 包 clean 与低城区。对比冻结原模拟器和同随机数同运算的编译 AR 一阶递推。要求每个接收 IQ 字节和分类一致。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

实际耗时、范围和逐项一致性见本页实测结果。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 实测结果

原 RTL-SDR 8 的 800 个物理包各回放 clean 和低城区。两次回放均使用已验证的同一批量冻结识别头、4 个信道进程及 N607 GPU 5。新快路只替代 Full 信道的状态刷新和一阶递推算法。1,600 个接收 IQ 逐字节一致，3,200 个冻结分类与归档一致。

| 范围 | 原实现 | 编译递推 | 耗时降幅 |
|---|---:|---:|---:|
| 低城区，含信道生成与识别 | 23.08 秒 | 19.50 秒 | 15.5% |
| clean 与低城区端到端 | 32.85 秒 | 28.68 秒 | 12.7% |

本轮是每条路径一次的实际同包回放。clean 不运行模拟器，观察到的 clean 墙钟差反映共享机器的测量波动。旧入口的本地发布导入问题已修复，N607 成功运行的实际提交在登记中。

[速度与逐包一致证据](project:/local_artifacts/20261130-phase1-lora-full-channel-throughput-s2026115579-r01/readback/lora.json)
