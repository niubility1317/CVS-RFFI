# 独立逐包归一化恢复：扩大时频锚点容量

- run_id：`20261208-phase1-independent-relative-map-wide-anchor-lora-wisig-s2026120801-r01`
- group_id：`phase1-independent-relative-map-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

LoRa 与 WiSig 各自从零训练同一恢复器。时频锚点两路宽度统一扩大，其余恢复模块的结构和同种子初始参数保持与同包表征版匹配。样本、损失及训练预算沿用该版。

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

## 实际启动

**VERIFIED。** N607 发布包校验和远端编译通过。LoRa 使用 GPU 3，WiSig 使用 GPU 7。两侧 worker 的 PID、工作目录、启动参数、物理 GPU 和日志增长均已核实，并通过原生 IQ、冻结教师梯度及源仿真闭合检查。

本机先验证 8,192 和 256 点两种输入在三个训练阶段都可反传。相对于同包表征对照，新增参数集中在时频锚点，同种子的其余 399 个状态张量逐项一致。完整恢复器从 1,069,969 参数增至 2,318,577 参数。逐包作用能量归一化、两阶段各两次共轭梯度和 45% 累积编辑上限保持不变。

两侧在自己的 960 个源 L 与 5,120 个源 U 上，从零执行 3,200 步锚点训练、1,600 步时域学习与 1,600 步实谱增益训练。此预登记的性能判断来自双侧冻结后源 V 七景独立评分。启动证据与本机检查分别归档于 `launch-verification.json`、`local-width-check.json`。
