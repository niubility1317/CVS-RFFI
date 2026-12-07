# R181 对齐相位与观测扰动联合反演

- run_id：`20261207-phase1-r168-phase-aligned-lora-wisig-s2026120541-r181`
- group_id：`shared-lora-wisig-phase-aligned-measurement`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING（两侧训练已核实）

## 目的与对照

保持 R180 同一网络和两阶段实际测量监督，恢复和接收作用探针使用共同的源仿真相位对齐坐标。LoRa 和 WiSig 各自从零训练。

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

## 恢复与接收作用的相位坐标

- 源缓存的对齐波形由原 Clean 乘以同包全局单位相位得到，波形原生长度和时间坐标照旧。训练恢复目标使用对齐波形，接收算子的探针与正反作用目标保留 R105 中相同的对齐坐标。两个展开始终拟合并使用同一个逐包估计接收作用。

- R60 源训练低城区的同包相位合成向量长度，LoRa 为 0.071 和 0.105，WiSig 为 0.442 和 0.448，分别对应对齐和因果输入裁窗。统计不读取识别器、TX、源 V 或目标数据。

- 实际无噪测量目标始终在接收 IQ 坐标。Clean 恒等目标、0.15 岭和全部损失权重、两阶段递进、数据、更新预算与 R180 一致。测试前向只读当前实收 IQ。

- 本地 12 项定向检查和独立 P0/P1 评审通过。两侧预测固定后独立评分，无正式目标访问。

## 发布核实

VERIFIED。控制器 PID 1717204，LoRa PID 1717404 在物理 GPU0，WiSig PID 1717397 在物理 GPU2。已核对工作目录、实际命令、显存和两个真实权重无查询 smoke。两侧均完成首次有限的实际源训练更新。发布归档传输 SHA 和远端编译通过。本地 12 项定向检查及单次独立 P0/P1 审查通过。
