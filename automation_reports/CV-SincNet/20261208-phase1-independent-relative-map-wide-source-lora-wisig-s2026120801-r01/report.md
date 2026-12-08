# 逐包作用能量归一化独立恢复：扩大本域源包覆盖

- run_id：`20261208-phase1-independent-relative-map-wide-source-lora-wisig-s2026120801-r01`
- group_id：`phase1-independent-relative-map-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

两域各自从零训练。每 RX 的合法 L/U 抽样加倍，保持恢复结构、两阶段调度、训练步数、损失和优化器。仅完成单种子源 V 七景诊断。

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


## 扩大本域训练样本

沿用相同结构、固定两阶段训练和同域源 Clean 软监督。每侧各五台源接收机，按同一抽样规则扩大至每台 384 个 L 包、2,048 个 U 包。两版源训练样本由同一种子按各自规模抽取。模型仍独立从零训练。比较固定源 V 上的锚点、完整归一化、同权重原方差与原小池结果。七景全部固定后独立评分。本轮目标数据保持关闭。

独立 P0/P1 复核及本地协议检查通过。预检已确认本域角色容量和新运行根。GPU1、GPU6 已按显存门槛启动。


## 启动读回

**VERIFIED。** 归档传输及远端编译通过。第一次控制器因显存变化在创建输出前退出。随后复用已发布归档，待两卡达到容量后启动。两侧命令、工作目录和 GPU 绑定已独立核实。WiSig 已通过无查询和 IQ 梯度检查。
