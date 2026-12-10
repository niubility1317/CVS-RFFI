# WiSig 同包时延、相位和固定门控 CG 拆解

- run_id：`20261210-phase1-factorized-wisig-stage-probe-s2026121281-r02`
- group_id：`evidence-conditioned-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态已完成源域评分。

## 目的与对照

使用已冻结源V同一批IQ，固定网络门控的粗恢复、第一阶段和完整输出，另测DURA原时频粗恢复、DURA第一阶段、固定时延补偿、离线真相位/尾段反事实。含clean操作只用于离线判别不可部署。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 同包结果

| 同包读出 | 六景净纠错 | Clean / 1200 | 低城区 / 1200 |
| --- | ---: | ---: | ---: |
| dura_final | 0 | 1171 | 1016 |
| dura_coarse | -4949 | 175 | 258 |
| dura_stage1 | -454 | 1171 | 863 |
| received | -687 | 1170 | 748 |
| delay_reflect | -837 | 1170 | 708 |
| delay_oracle_phase | -676 | 1170 | 744 |
| delay_oracle_phase_tail | -276 | 1170 | 854 |
| learned_geometry | -879 | 1170 | 705 |
| same_gate_coarse | -1075 | 1170 | 649 |
| same_gate_stage1 | -1192 | 1170 | 604 |
| full | -1226 | 1170 | 585 |

主对照为 WiSig 原 DURA v1.0，六景共 7,200 个包景，DURA 判对 6,692 条。原 DURA 粗恢复是内部状态，将它单独送到冻结识别头得到的低分说明不能拿它当最终输出。原版第一阶段到最终阶段净增 454 条。

固定最终门控和接收算子，将新模型状态从粗恢复替换为第一阶段和第二阶段，净差为 −1075、−1192、−1226。阶段更新在当前分布上逐步增加误判。保持同包固定延迟的结果比直通少 150 条。离线干预把 clean 全局相位补入后增加 161 条，再补入真 clean 尾部 24 点增加 400 条，仍少于 DURA 276 条。固定延迟读出使用场景分支，含真相位、尾部的读出为不可部署的离线反事实。

源 U 抽查的 320 包中，尾部 24 点的包能量占比中位数为 9.93%。即使提供前 232 点的干净前缀，反射尾的相对能量误差为 1.933。以 12、24、40 点前文匹配反查同包历史片段，软合成误差仍为 0.954、0.970、0.954（零尾为 1）。该抽查支持显式区分可观测区域和补全不确定性。

两批矩阵冻结后由独立 CPU 按物理包读取真实标签。原 r01 版本的模型加载签名错误发生在第一次预测前，此 r02 完成全部同口径重放。
