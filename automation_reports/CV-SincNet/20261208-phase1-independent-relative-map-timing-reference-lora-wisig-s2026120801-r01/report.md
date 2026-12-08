# 独立逐包归一化恢复：可靠时延原生参考

- run_id：`20261208-phase1-independent-relative-map-timing-reference-lora-wisig-s2026120801-r01`
- group_id：`phase1-independent-relative-map-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING（已核实双侧实际启动）

## 目的与对照

两侧各用本域源 L/U 从零训练同一恢复器。源 Clean 与同包模拟去噪信号的时延可靠时采用原生采样坐标，其余仍由本域冻结教师选最小改动参考。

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

## 可靠时延的共同参考规则

两侧使用同一恢复器、原生 IQ 接口、逐包作用能量归一化、四步 CG 和 45% 累计编辑上限。每侧只用本域 960 个源 L、5,120 个源 U 和本域冻结教师，从零训练 3,200 步锚点、1,600 步时域修正及 1,600 步实增益。保持最小改动版的物理抽样、模拟视图、优化器及冻结评分矩阵。无恢复权重继承，训练不读取源 V、源 U 的 TX 或目标。

在源训练中，对每包同域 Clean 与同次模拟的去噪接收信号作 ±48 点零边界复相关搜索。若最佳时延绝对值至少 8 个采样点，且对齐后复相关幅值至少 0.80，则使用原生 Clean 采样坐标监督锚点和时域修正。原生 Clean 先按实收 RMS 缩放，冻结教师不接受其余量时退回原始 Clean。其余包仍在可行参考中选 RMS 改动最小的一条。两侧共用同一规则和门限，按包读取参考选择。

## 留出源 U 的时延依据

每侧 60 个留出包。表中是可靠时延规则要求使用原生 Clean 坐标的包数。两侧全部参考仍保持同包 Clean 教师的判决，此处只测参考可达性。

| 场景 | LoRa 原生坐标 | WiSig 原生坐标 |
| --- | ---: | ---: |
| 高郊区 | 0 | 60 |
| 中郊区 | 0 | 60 |
| 低郊区 | 0 | 59 |
| 高城区 | 0 | 56 |
| 中城区 | 1 | 55 |
| 低城区 | 1 | 41 |

另在同一批留出包用仿真真实接收系数分离相位校正、镜像消混和主径时延。LoRa 低城区带噪输入的 Clean 教师匹配由 26 增至 27，去除模拟噪声后，加入真实接收相位校正由 46 增至 59。WiSig 低城区同时校正相位及主径时延时，带噪输入由 39 增至 42，去噪输入由 42 增至 48。冻结模型估计的接收系数未复现真实相位与时延的联合收益。诊断仅用源 U、同次仿真分量和本域教师。量化见 `local_artifacts/20261208-phase1-independent-relative-map-timing-reference-lora-wisig-s2026120801-r01/heldout-delay-reference.json` 及双侧 `frontend-timing-controls.json`。前版实际表现见[独立评分](../20261208-phase1-independent-relative-map-source-reference-lora-wisig-s2026120801-r01/report.md)。

## 定向验证

已实算两种原生长度的正负时延、弱相关保护和原始 Clean 回退，验证两视图计数及各训练阶段的梯度。关闭新规则时旧参考逐元素一致。项目要求的一次独立 P0/P1 复核通过，正式目标入口拒绝本源候选。

## 启动核实

**VERIFIED。** N607 发布包一致，远端编译通过。LoRa GPU3 和 WiSig GPU7 的进程、命令、工作目录和日志增长匹配本轮。两侧真实源 IQ 无目标 smoke、本域冻结教师梯度及模拟信号回放均通过。启动证据见 `local_artifacts/20261208-phase1-independent-relative-map-timing-reference-lora-wisig-s2026120801-r01/launch-verification.json`。

实际源行、仿真 ID 和两条视图均已读回，分别与各自的最小改动前版逐项相同。WiSig 已生成参考，12,160 条训练观测中有 10,473 条按可靠时延规则使用原生 Clean 坐标。LoRa 尚在生成参考。本次读回见 `local_artifacts/20261208-phase1-independent-relative-map-timing-reference-lora-wisig-s2026120801-r01/reference-start-readback.json`，匹配的源 V 预测与独立评分待训练冻结。
