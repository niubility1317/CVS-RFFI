# 冻结恢复器的源域扰动／算子反事实

- 实验：`20261206-diagnostic-frame-oracle-lora-wisig-s2026120541-r32`；代码 `e60a4e3668695fc8cac43f2dad677c0e5a2c9cae`。
- 两侧分别取 60 个未用于训练的本侧源 U 包，对低郊区、低城区各生成受扰观测；不读取 TX 真值和目标数据，不进行训练。
- 用同一侧冻结识别器对同包 Clean 的判决作为无标签参照，统计受扰恢复后的判决一致数；这是一致性代理指标。已知噪声和仿真算子只用于本诊断。
- known_action 仅替换求解方程中的作用和伴随，阶段残差和最终坐标仍使用模型估计；因此该对照不代表整个前向均使用真实算子。

每个单元格为 60 包中与 Clean 判决一致的包数：

| 数据集／场景 | 模型 | 原始受扰 | 学习恢复 | 关停增益 | 已知噪声 | 已知求解算子 | 二者均已知 | 噪声方向余弦中位数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| lora / practical_low_suburban | frame64 | 25 | 25 | 23 | 31 | 18 | 25 | 0.320 |
| lora / practical_low_suburban | frame256 | 25 | 25 | 23 | 31 | 18 | 26 | 0.273 |
| lora / practical_low_suburban | parent | 25 | 23 | 22 | 29 | 17 | 24 | 0.573 |
| lora / practical_low_urban | frame64 | 16 | 19 | 16 | 25 | 12 | 19 | 0.642 |
| lora / practical_low_urban | frame256 | 16 | 18 | 16 | 25 | 14 | 20 | 0.610 |
| lora / practical_low_urban | parent | 16 | 19 | 18 | 23 | 13 | 19 | 0.791 |
| wisig / practical_low_suburban | frame64 | 50 | 51 | 51 | 56 | 47 | 49 | 0.328 |
| wisig / practical_low_suburban | frame256 | 50 | 51 | 51 | 56 | 47 | 49 | 0.318 |
| wisig / practical_low_suburban | parent | 50 | 51 | 51 | 56 | 47 | 48 | 0.336 |
| wisig / practical_low_urban | frame64 | 38 | 38 | 37 | 38 | 31 | 32 | 0.345 |
| wisig / practical_low_urban | frame256 | 38 | 37 | 38 | 38 | 31 | 32 | 0.341 |
| wisig / practical_low_urban | parent | 38 | 36 | 36 | 38 | 30 | 32 | 0.359 |

frame256 的已知噪声相对学习恢复：LoRa 低郊区 31 对 25、低城区 25 对 18；WiSig 低郊区 56 对 51、低城区 38 对 37。这里是小样本、无标签代理计数，未保存任意两种模式的逐包交叉表；应进一步用配对源验证确认。已知求解算子的单独替换在四格中均减少一致数，可能与其只替换求解作用、其余阶段保持估计作用有关，尚不足以断定算子估计正确或错误。

实际执行：N607，LoRa GPU7、WiSig GPU0；LoRa 进程 3606941，结果与日志分别保存于本地工件目录。两侧状态、60 包数和零真值／目标读取经结果文件核验。下一轮只改变噪声方向监督强度，沿用共享结构、独立训练和事前源域门槛。
