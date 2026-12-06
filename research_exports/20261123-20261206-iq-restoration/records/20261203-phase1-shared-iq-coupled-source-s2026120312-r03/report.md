# LoRa 与 WiSig 共用 IQ 恢复器首轮源域筛查

- run_id：`20261203-phase1-shared-iq-coupled-source-s2026120312-r03`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

两侧原生网格，同一模型类及训练配方。独立从零拟合残差、物理一致性、物理一致性加正实谱增益三行。用同一冻结默认头在 Clean、低郊区、低城区比较，并做组件关停、等编辑量对照及求解前后增益诊断。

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

## 系统技术停止

**FAILED。** 两侧真实冻结识别器 smoke 均通过。LoRa 采样进程在 spawn 阶段无法从旧归档导入当前发布模块。WiSig 缓存已生成，三个拟合进程在旧版 Torch 的 mmap 路径类型检查处退出。两侧均无权重、预测或评分，目标访问为零。

LoRa 已确认属于本 run 的残留控制器和准备进程，以及其资源追踪子进程，因 spawn 系统错误精确停止。远端原文件和日志保留。替代版本先从当前发布目录解析 LoRa spawn，并使用字符串文件名加载 WiSig 缓存。
