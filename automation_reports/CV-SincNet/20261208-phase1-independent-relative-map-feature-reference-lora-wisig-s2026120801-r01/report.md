# 独立逐包归一化恢复：同包 Clean 表征约束

- run_id：`20261208-phase1-independent-relative-map-feature-reference-lora-wisig-s2026120801-r01`
- group_id：`phase1-independent-relative-map-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

LoRa 与 WiSig 各自从零训练同一恢复器。沿用可靠时延和最小改动的源波形参考，在锚点、时域先验与实谱增益训练中加入自身冻结识别器的同包 Clean 包级表征约束。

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

N607 启动已核实。LoRa 使用 GPU 3，WiSig 使用 GPU 7。两个进程的工作目录、启动参数和实际 GPU 与预登记一致，发布包传输校验与远端编译均通过。两个原生长度都通过无目标样本验证、同域识别梯度检查、160 维 Clean 表征梯度检查和源仿真成分检查。

LoRa 用 W24 E104 的融合包级表征，WiSig 用 Tri-SIG-TIME SSL 默认分类头的输入。两侧训练均最小化同包余弦距离，权重均为 1。锚点和时域阶段的识别梯度去掉与波形梯度相反的分量，再限制到波形梯度范数的 50%。实谱增益阶段保持原判决损失，并附同包表征约束。

在未参与上一版训练的源 U 低城区诊断中，各取 40 包。在相当于输入 RMS 的 0.5% 的步长下，表征距离在 LoRa 的 35 包和 WiSig 的 40 包上降低，Clean 分布 KL 分别在 29 包和 38 包上降低。这个诊断只检验局部梯度。候选冻结后将分别评估 Clean 和六种 practical 场景，核对与前版及各自基准的同包改对、改错和净变化。

实际启动证据保存在本机实验归档的 `launch-verification.json`。当前为源域阶段，正式测试尚未启动。
