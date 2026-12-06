# LoRa W24 RTL 留出诊断本机环境恢复

- run_id：`20261125-phase1-lora-pamf-native24-source-rtlholdout-s2026092702-r02`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

同一 LoRa 固定物理划分，使用合法源 L 中的四台非 rtl_1 接收机 2240 包，在本机只训练 48 轮监督，从零训练 W24 原版和 ±0.5 原生样点训练增强版。两个检查点都冻结后一次完整源 V 读数，按 2400 条留出接收机与 9600 条已见接收机报告。诊断不访问 U 或目标，不向正式五源训练继承参数。 首次仅在 Windows 缓存路径处失败，代码、源数据与矩阵相同。用显式缓存环境重启并保留旧目录。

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

## 本机恢复验证

保留前一版从缓存路径失败的日志与部分目录。恢复版使用新的不可覆盖目录。第一次恢复启动在导入前退出，尚未创建输出根；已修正包装入口的本地仓库搜索路径，并保留该次启动日志。实际 RTX 5070 Ti 上的优化器运行成功，PID 与命令行已核对。首行已产出第 17 轮，留出源域的 V 仍未用于拟合。

## 正式源留出结果

两行均完成 48 轮、3360 步，在任何 V 读取前分别固定。RTL 留出源 V 为原版 1954/2400（81.4167%），半样点 1960/2400（81.6667%）。其余四台已见源 V 对应 9473/9600 和 9468/9600。这个四源诊断的半样点收益为留出端 6 包和已见端 −5 包。零 U、目标或星地读取。

## 留出分支消融

移除原生首尾残差后，原版 RTL 留出正确从 1954 降到 1906，半样点从 1960 降到 1864。首尾残差在真实未见源 RX 提供净收益。以很小残差比例替换原权重的效果在两行不一致。只读结果位于 source_heldout_boundary_ablation/heldout_branch_ablation.json。

原版在真实 L 小批量的原始主干及联合 logits 中心化范数中位数分别为 3.3544 与 8.2393。原始主干仍可训练且存在梯度，未对权重做更新。结果位于 source_heldout_boundary_ablation/source_core_scale.json。
