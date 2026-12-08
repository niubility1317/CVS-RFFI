# 逐包归一化分阶段恢复正式测试：LoRa 渲染重启与 WiSig 原预测复用

- run_id：`20261208-phase1-independent-relative-map-anchor-repair-lora-wisig-s2026120801-r03`
- group_id：`phase1-independent-relative-map-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING（正式 LoRa Practical 已验证通过启动并继续预测）

## 目的与对照

在保留当前发布为 spawn 首选路径的基础上，修复 Python 子进程命名空间归档导入。r01 固定权重、LoRa 首个 Clean 向量和持续健康的 WiSig 预测复用。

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

## 精确续接

沿用 [r01](../20261208-phase1-independent-relative-map-anchor-repair-lora-wisig-s2026120801-r01/report.md) 的两份全部 4,800 步权重、原 LoRa 首个 Clean 向量及原 WiSig 生成的完整预测。LoRa 修复只涉及归档 Python 命名空间的渲染模块加载。新解释器中已复现 r02 错误，并以 8,192 点合成 IQ 核实历史信道渲染输出。两侧目标预测全部冻结后才按原验收矩阵分别从独立 CPU 进程评分。

## 启动读回

**VERIFIED。** 独立核实 N607 控制器及本轮 LoRa 进程的命令、工作目录、GPU 绑定与日志增长。真实权重检查通过，首个 Clean 正确复用，首台接收机的前三个 Practical 场景各完成 2,000 包。原 WiSig 继续运行，未重启。

## WiSig 正式预测已冻结

**VERIFIED。** 原 WiSig 预测进程健康完成，168,000 个物理包的七个 int16 预测向量均已校验。物理 ID 与既有 DURA v1.0 对照完全一致。真值尚未读取，等待 LoRa 的同契约全量预测冻结。
