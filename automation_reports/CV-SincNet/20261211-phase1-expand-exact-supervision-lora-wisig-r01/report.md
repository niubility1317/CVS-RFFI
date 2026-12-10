# 扩大逐包精确相位和接收反投影监督

- run_id：`20261211-phase1-expand-exact-supervision-lora-wisig-r01`
- group_id：`evidence-conditioned-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态为双侧缓存已生成并独立核验。

## 目的与对照

分别在已登记的 R60 源 U 侧扩展相位与反投影标签。每侧维持 360 留出与原 6,030 拟合包，新增平衡的 4,770 拟合包。两侧分别重放相同 practical 实例核对物理波形，不训练恢复器。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

| 数据集 | 原拟合包 | 新拟合包 | 其中 24 点时移 | 保留原留出 | 新旧核对行 |
|---|---:|---:|---:|---:|---:|
| WiSig | 6,030 | 10,800 | 5,400 | 360 | 6,390 |
| LoRa | 6,030 | 10,800 | 5,400 | 360 | 6,390 |

每侧两类缓存都保存按原物理行序排序的 11,160 行。独立读取各自的旧缓存和新缓存，比较复用行的相位、反投影及法方程局部对角。两侧逐行校验均通过，重叠行的最大反投影差均为 0。每组拟合子集保留原有 603 包，再新增 477 包，原 36 个分层留出包保持不变。

远端输出为本 run 下各自 `wisig` 和 `lora` 的 `phase_targets.pt` 与 `normal_targets.pt`。重放只读取已登记源 U 物理 IQ 和同侧模拟器设定。源 V、正式目标和模型权重均未读取。当前三版相位与形状训练使用另一个 run 的原 6,030 包缓存。

核验结果见 [逐侧缓存核对](verified-supervision.json)，状态见 [事件记录](events.jsonl)。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
