# 共享无新增噪声接收波形与双向 DURA 源域验证

- run_id：`20261206-phase1-shared-receive-waveform-lora-wisig-s2026120541-r01`
- group_id：`phase1-shared-receive-waveform`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

同一原生结构分别在 LoRa 与 WiSig 源 U 从零训练，比较同预算单向、双向、双向加受限算子细化。源 V 冻结后执行增益、噪声、算子和延迟的同包干预。双侧通过才扩为三种子目标七景。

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

N607 初次发布 **FAILED**。归档与编译通过，两侧准备进程在 PyTorch 2.1 加载同一来源的缓存时均退出。错误为 `ValueError: f must be a string filename in order to use mmap argument`。状态表和两侧准备日志证明本轮未启动任何训练、预测或评分。已用本机 PyTorch 2.1 复现。保留 r01 目录，r02 仅调整缓存文件名类型并保留同一科学矩阵。

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
