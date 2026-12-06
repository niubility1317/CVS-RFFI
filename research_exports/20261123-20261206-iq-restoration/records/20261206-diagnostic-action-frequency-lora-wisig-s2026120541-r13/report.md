# 双侧源 U 接收作用线性频偏解释诊断

- run_id：`20261206-diagnostic-action-frequency-lora-wisig-s2026120541-r13`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

固定r07/noise64，源U已知Clean和无噪声仿真信号以FFT相关搜索正负64 cycles范围、0.25 cycle网格的单一频偏，再拟合同一七抽头FIR；同包对比不带频偏的最小二乘FIR。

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

VERIFIED。两侧各自使用原合法源U的60个拟合外物理包和两个困难场景。固定既有本侧恢复器，已知原Clean、无噪声受扰分量及采样起点只用于源域反事实。先在±64 cycles范围以0.25 cycle网格搜索FFT相关峰，再拟合七抽头FIR。静态FIR使用同参考及相同FIR后时移顺序。训练更新、源TX真值和目标访问均为零。

| 数据集 | 场景 | 静态FIR | FFT选频后FIR | 频率绝对值中位数／95分位（cycles/包） |
| --- | --- | ---: | ---: | ---: |
| lora | practical_low_suburban | 0.912 | 0.113 | 0.75／3.29 |
| lora | practical_low_urban | 0.967 | 0.139 | 0.75／6.75 |
| wisig | practical_low_suburban | 0.050 | 0.050 | 0.00／0.00 |
| wisig | practical_low_urban | 0.206 | 0.206 | 0.00／0.00 |

误差为拟合残差RMS除以同包真无噪声受扰信号RMS，列出60包中位数。LoRa低城区静态FIR残差为0.967，FFT选频后为0.139；该场景线性频率绝对值中位数0.75 cycles/包、95分位6.75 cycles/包。WiSig低城区两者中位数均约0.206。60包的拟合频率均未触及搜索边界。原生两个长度和两种取样起点的合成13.25 cycles正向构造测试通过。

频率使用已知源参考和仿真信号来选取，所得FIR并非对每个频率联合优化的全局上界。诊断只说明包内线性相位可以解释该源仿真中的部分作用误差，部署端是否能由单包受扰IQ估计仍待独立训练和识别验证。
