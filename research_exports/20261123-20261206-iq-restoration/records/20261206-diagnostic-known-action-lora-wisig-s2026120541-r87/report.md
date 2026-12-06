# 留出源包已知接收作用反事实

每侧复用本侧 60 个与实际训练池互斥的源 U 物理包，低郊区／低城区模拟；分别冻结 r75 hard05 与 r83 两版。对同包比较学习前向、已知模拟噪声、已知模拟接收作用 A/A*、已知作用和噪声四种读出。已知作用在两个阶段的残差和求解中一致使用，最终映射保留模型自身时移；模拟器逐包核对作用在相位对齐参考上重建无噪信号。

记录各读出对训练同坐标参考的 NMSE 中位数，以及本侧冻结默认 F 与同包 Clean 判决的一致数及配对变化。一致数是无标签代理，非真实 TX 准确率；模拟噪声和作用仅作源诊断，不进入训练或目标推理。无源 V、TX 真值和目标数据读取。

LoRa 原生 8192 点，WiSig 256 点；先执行同侧真实权重和默认头无查询 smoke。代码 e3f39cca8575f589b3580b2a816bb882a55d4e88；两长度已知作用／噪声两阶段一致性测试及独立 P0/P1 审查通过。N607 GPU5/2 空闲 5868/4206 MiB，源版已评分且 target_reads=0，run/release 未占用，r85 四卡保持。完整路径、命令和停止规则见 experiment.json。

## 启动核验

发布包校验与远端编译通过；控制器 PID 4145047、CWD 和命令已核实。两侧真实权重及默认头无查询冒烟通过，LoRa worker 4145077（GPU5）、WiSig worker 4145078（GPU2）；初始状态 RUNNING，target_reads=0。

## 留出源 U 结果

各侧每场景 60 个训练池外物理包。同一冻结模型中，列出学习前向、已知噪声、已知接收作用、二者同时已知时，与同包 Clean 的冻结 F 判决一致数。数值是无标签代理，非真实 TX 准确率；最终输出仍使用模型自身时移。

| 数据集／场景／模型 | 学习 | 已知噪声 | 已知作用 | 已知作用与噪声 | 输出 NMSE 中位数：学习／已知作用 |
|---|---:|---:|---:|---:|---|
| lora / practical_low_suburban / r75_hard05 | 21 | 32 | 15 | 26 | 1.1340／0.2305 |
| lora / practical_low_suburban / overlap025 | 22 | 32 | 16 | 29 | 1.1541／0.1611 |
| lora / practical_low_suburban / overlap100 | 22 | 31 | 19 | 28 | 1.1662／0.0947 |
| lora / practical_low_urban / r75_hard05 | 16 | 25 | 11 | 22 | 1.1919／0.3824 |
| lora / practical_low_urban / overlap025 | 14 | 21 | 11 | 24 | 1.1940／0.3285 |
| lora / practical_low_urban / overlap100 | 17 | 22 | 16 | 20 | 1.2248／0.2681 |
| wisig / practical_low_suburban / r75_hard05 | 51 | 56 | 53 | 57 | 0.0102／0.0063 |
| wisig / practical_low_suburban / overlap025 | 51 | 56 | 53 | 57 | 0.0103／0.0059 |
| wisig / practical_low_suburban / overlap100 | 51 | 56 | 52 | 57 | 0.0103／0.0062 |
| wisig / practical_low_urban / r75_hard05 | 36 | 36 | 32 | 37 | 0.3829／0.6317 |
| wisig / practical_low_urban / overlap025 | 36 | 37 | 33 | 37 | 0.3832／0.5832 |
| wisig / practical_low_urban / overlap100 | 37 | 37 | 33 | 35 | 0.3935／0.6342 |

例如 LoRa 低城区 r83 overlap100 在已知作用下 NMSE 中位数从 1.2248 降至 0.2676，而一致数由 17 降至 16；WiSig 低城区该模型一致数从 37 降至 33。结果说明波形误差降低本身未建立身份判决收益，且已知作用并未稳定改善此留出面板。模拟作用替换保留了模型时移、先验和输出映射，不能将差异归因于单一模块；样本量各 60 包。逐包配对改一致／改不一致和全部 NMSE 见 known-action.json。

两侧 COMPLETE，source_truth_reads=target_reads=0；已知噪声与已知作用均为模拟诊断，不用于部署。
