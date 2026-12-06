# 双侧源 U 接收作用估计和短 FIR 表达误差

- run_id：`20261206-diagnostic-action-fit-lora-wisig-s2026120541-r12`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

冻结r07/noise64，使用各侧5源RX共60个拟合外U包。对模拟信号分量比较模型估计作用、独立最优单复系数和七抽头FIR，并核对相位对齐参考的冻结判决。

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

## 已核实的源域作用拟合

VERIFIED。LoRa和WiSig各自使用五个源RX的60个拟合外源U物理包。每侧分别读取自己的原生IQ及r07/noise64冻结模型。两个困难场景使用相同已登记源仿真，真实无噪声分量、相位对齐参考和采样起点只用于机制诊断。未读取真实TX或目标，未训练。

| 数据集 | 场景 | 原始Clean代理匹配（相位对齐参考／实收） | 当前估计作用 | 事后最佳单复系数 | 事后最佳七抽头FIR |
| --- | --- | ---: | ---: | ---: | ---: |
| lora | practical_low_suburban | 60/60／25/60 | 1.116 | 0.914 | 0.912 |
| lora | practical_low_urban | 60/60／16/60 | 1.399 | 0.974 | 0.967 |
| wisig | practical_low_suburban | 58/60／50/60 | 0.101 | 0.073 | 0.050 |
| wisig | practical_low_urban | 52/60／38/60 | 1.111 | 0.456 | 0.206 |

作用列为相对于同包真无噪声受扰信号RMS的残差RMS中位数，越小表示拟合越接近。七抽头FIR以已知参考和已知无噪声信号逐包最小二乘拟合，其时移顺序与部署的 FIR 后采样时移一致；属于事后源域反事实。每侧30个已对齐起点、30个保留数值延迟起点，分组、95分位和秩条件记录于JSON。

LoRa低城区的七抽头拟合中位残差0.967，提示当前短时不变线性作用难以解释这批完整包的源仿真受扰分量。WiSig低城区七抽头为0.206，当前估计作用为1.111，提示七抽头表达和当前估计之间仍有明显差距。结果仅在所测源仿真及其坐标下成立；拟合误差本身未证明识别收益。

WiSig相位对齐参考在低城区与原Clean冻结判决一致52/60。后续候选需要同规则处理参考相位和包内时变接收作用，不能用两侧专属模型补偿。
