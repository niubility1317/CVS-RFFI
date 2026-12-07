# 逐包模拟器算子联合求解与实增益

- run_id：`20261207-phase1-simulator-joint-real-gain-lora-wisig-s2026120541-r158`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

在双方合法源 U 分别从零训练，实际接收算子贯穿初始反演和两次求解，标称噪声功率约束估计，匹配训练关停与同权重关停用于识别时频实增益贡献。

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

## 预登记方法与验收

将真实施加的本包接收作用放进初始化、投影、伴随和全部求解。标称噪声功率与实收 RMS 决定正则和扰动预算。时频实系数乘在网络估计的扰动谱上，受同一噪声预算限制。求解器用校正后的观测创新和在原生源坐标计算的时域先验更新同一个状态。随后用该状态重新计算观测残差和估计。Clean 的零噪声、恒等接收作用在结构上恢复原波形。

各侧分别从头训练有实增益与训练关停两臂，复用各自合法 R60 源 U 配对，1,280 更新、有效 batch 20。源 U 的 Clean 和无噪观测仅参加损失。预测阶段比较新候选与物理初始态、同预算关停、同权重关停、第一阶段、R145 及两条冻结强对照。每侧固定 600 个源 V 包，每包 Clean、低郊区、低城区。两侧预测全部固定后独立 truth-last 评分。读取模拟器逐包元数据的结果仅适用于这一输入条件。

## N607 发布核实

VERIFIED。Git 提交 `62c717c374b413de2fc6c7d65d351d717d6f5ce2`。归档传输与远端编译通过。控制器 PID 1353577。LoRa GPU3 的独立训练进程 PID 1353664，WiSig GPU7 的 PID 1353665。已读回进程工作目录、命令、物理卡和日志增长。两条冻结识别器 smoke 均已通过，双方已完成实际优化更新。原生长度分别为 8,192 与 256。
