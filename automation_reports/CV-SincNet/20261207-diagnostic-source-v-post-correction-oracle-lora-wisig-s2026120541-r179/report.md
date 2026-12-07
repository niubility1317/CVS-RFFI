# R179 冻结 R175 同包剩余扰动精度诊断

- run_id：`20261207-diagnostic-source-v-post-correction-oracle-lora-wisig-s2026120541-r179`
- group_id：`shared-lora-wisig-post-correction-oracle`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING（双侧无查询冒烟已通过）

## 目的与对照

只在实际求解采用岭参数前替换估计剩余扰动。分别干预首阶段、第二阶段和两阶段，定位估计偏差是否限制已冻结模型的纠错。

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

## 诊断矩阵

- 使用源仿真无附加扰动观测 s。每阶段先完成网络的直接扰动与有剂量实增益，按实际测量 m 计算相对剩余功率 P(m−s)／P(m)，在 R175 原范围截断后加到 0.05，取倒数更新求解权重。

- 单独干预第二阶段时，首解重复校验一致。含首阶段干预时其实际进入求解的修正观测保持一致。阶段二对新状态重新估计，剩余功率针对其新校正测量重新计算。

- 两侧各 600 个物理包和原默认识别头，预测完整冻结后独立 CPU 评分。模拟数据不进入任何正式推理。

## 发布核实

VERIFIED。控制器 PID 1692050，LoRa 预测 PID 1692073 在物理 GPU7，WiSig 预测 PID 1692072 在物理 GPU6。已回读工作目录、实际命令、GPU 占用和两侧无查询真权重冒烟。发布归档传输和远端编译通过。本地 8 项定向检查及单次独立 P0/P1 审查通过。
