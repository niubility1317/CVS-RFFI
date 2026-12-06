# LoRa PAMF-Tri 分组包特征联合训练

- run_id：`20261125-phase1-lora-pamf-tri-clean-groupfusion98-m2-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

原划分与种子 2026092702，从零训练两个 384×8 PAMF-Tri。现有分类头前增加分组归一、独立投影和零初始输出的融合残差。只比较 SiLU 与 exp(-0.5×x²)−0.5，两行保持 96L＋16 REPL、U16。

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

## 源域频带诊断

原始 1 MHz 合法 L_s/V 的频带能量距离对照，强制在不同源 RX 间匹配。带内、64–185 kHz 两侧、200–490 kHz 两侧准确匹配依次 16.19%、11.53%、9.08%。仅使用能量统计，不能推断相位、延迟等信号贡献。

把 100–160 kHz 余弦过渡低通直接加到相位锚定冻模型时，V 从 11700 降到 10008。10% 软衰减使该模型升到 11731，但同施于另一独立冻结 first_phase 从 11685 降到 11682；20% 或更强两台均变差。保留原输入，把该结果记录为对固定滤波路径的反证。

完整源诊断路径 project:/local_artifacts/20261125-phase1-lora-pamf-tri-clean-groupfusion98-m2-r01/native_source_spectrum/dc-safe/source_spectrum_distances.json、project:/local_artifacts/20261125-phase1-lora-pamf-tri-clean-groupfusion98-m2-r01/clean_bandwidth_source/weak-versus-strong/source_bandwidth_sensitivity.json、project:/local_artifacts/20261125-phase1-lora-pamf-tri-clean-groupfusion98-m2-r01/clean_bandwidth_source/phase-replication/source_bandwidth_sensitivity.json。没有目标读取。


## 分组训练和消融结果

| 变体 | 冻结轮 | 源训练正确数 | 源验证正确数 |
|---|---:|---:|---:|
| SiLU | E104 | 2800/2800 | 11614/12000 |
| 径向 | E112 | 2800/2800 | 11666/12000 |

径向版第100轮与相位锚定同轮相差 −55 个正确包，其中 RTL-1 相差 −53。源域冻结消融复现 SiLU 11614/12000 和径向 11666/12000。整条分组残差关闭后分别为 2543 和 9157。径向引入分数尺度相对原路径的 10%、50%、90% 分位为 0.627、0.993 和 1.986。冻结模型上统一缩小残差未改善总体 V；单独去掉径向首尾差组多 10 个正确包，属于在联合训练后的操作诊断。两行低于源门槛，没有目标访问。

源证据见 project:/local_artifacts/20261125-phase1-lora-pamf-tri-clean-groupfusion98-m2-r01/source_final_verified.json、project:/local_artifacts/20261125-phase1-lora-pamf-tri-clean-groupfusion98-m2-r01/frozen_group_ablation/group_radial_scale.json、project:/local_artifacts/20261125-phase1-lora-pamf-tri-clean-groupfusion98-m2-r01/frozen_group_ablation/group_silu_ablation.json。

