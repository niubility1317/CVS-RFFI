# R188 固定精确减扰的末段算子分量

- run_id：`20261207-diagnostic-source-v-late-action-components-lora-wisig-s2026120541-r188`
- group_id：`shared-lora-wisig-late-operator-components`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING（两侧预测已核实）

## 目的与对照

在 R180 冻结权重上沿用 R183 完整同包三景。冻结首解与精确减扰，只在第二阶段求解中逐项简化真接收算子。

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

## 第二阶段真算子的四个分量对照

固定 R180 首解与精确减扰。完整末段真算子采用同包传播核、主通道和 IQ 镜像。本轮逐项改为时间平均传播核、去镜像、包中心的主通道相位或包内 RMS 主通道幅度。变化只进入第二阶段的正向算子、伴随和 CG12。

各侧各 600 个源 V 包，Clean、低郊区和低城区保持 R183 同一个物理面板。逐包复验已有学习及精确对照。先完成两侧全部预测，再由独立 CPU 进程读取源真值。无训练和正式目标访问。

本地 11 项定向测试通过。单次独立发布审查通过。

## 发布核实

VERIFIED。控制器 PID 1799540，LoRa 预测 PID 1799575 在物理 GPU2，WiSig 预测 PID 1799574 在物理 GPU4。两侧实际命令、工作目录、GPU 进程、真实权重无查询试跑和日志增长已核实。WiSig 已写出 Clean 与低郊区，并逐包复验 R180 和 R183 固定锚点。发布归档 SHA 和远端编译通过。正式目标读取为零。
