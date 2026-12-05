# 真实源接收作用下的求解强度和相位坐标诊断

- run_id：`20261206-diagnostic-oracle-solver-lora-wisig-s2026120541-r10`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

独立固定r07两侧noise64，从相同受扰观测中代入真噪声与源仿真真接收作用。相同源U留出包上比较三个物理一致性权重和两组CG迭代，并读取仿真Clean参考的冻结分类。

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

## 独立源域诊断结果

VERIFIED。每侧分别在各自五个源接收机的60个拟合外源 U 包上，复用同一受扰仿真及固定 r07 noise64 权重。识别指标是输出与该包原始 Clean 的冻结分类器预测一致数。该诊断未使用真实 TX、目标数据或训练更新。

| 数据集 | 场景 | 直通 | 同包相位对齐参考 | 真噪声及真作用，权重0.7 / CG2 | 真噪声及真作用，权重3 / CG2 | 真噪声及真作用，权重3 / CG8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| lora | practical_low_suburban | 25/60 | 60/60 | 37/60 | 55/60 | 58/60 |
| lora | practical_low_urban | 16/60 | 60/60 | 22/60 | 44/60 | 46/60 |
| wisig | practical_low_suburban | 50/60 | 58/60 | 55/60 | 57/60 | 56/60 |
| wisig | practical_low_urban | 38/60 | 52/60 | 37/60 | 41/60 | 40/60 |

固定真实噪声和真实作用时，两侧低城区的求解强度从0.7提高至3.0使匹配分别增加22包和4包。两步和八步的变化较小。该反事实使用真作用与真噪声，只支持源域机制定位。WiSig相位对齐的Clean参考在低城区与原Clean冻结判决一致52/60，提示参考坐标存在可观测的判决差异。真实作用下输出相对对齐参考的RMS、各RX和改对改错见结果JSON。

所有训练输入继续保持数据集独立。下一轮如验证求解强度，应先固定训练配方并从零训练双侧独立权重，以实际估计作用和扰动参与求解。
