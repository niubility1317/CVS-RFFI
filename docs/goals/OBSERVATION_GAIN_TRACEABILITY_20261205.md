
# LoRa 与 WiSig 共享观测端实增益恢复

依据 2026-12-05 用户所附报告第五节。首轮单种子源域筛查。两侧共享结构和规则，分别从零训练。

| ID | 来源 | 验收项 | 位置 | 状态 | 证据或说明 |
|---|---|---|---|---|---|
| D1 | 第五节步骤 1 | 接近恒等、原生变长、包内上下文 | observation_gain.py | verified | 两种 IQ 表示、两种原生长度 |
| D2 | 第五节步骤 1、3 | 短复 FIR、相位、伴随、观测精度、两阶段求解 | observation_gain.py | verified | 伴随内积与线性系统 |
| D3 | 第五节步骤 2、3 | 从受扰残差学方向，实增益调量，校正同一状态的观测项 | observation_gain.py | verified | 观测端与先验端公式的匹配干预 |
| D4 | 第五节监督 | 源 U 同物理包、固定受扰信号、独立噪声，精确观测坐标噪声监督 | observation_gain_train.py | verified | 模拟器 trace、配对分解 |
| D5 | 第五节监督 | 同包恢复一致和 Clean 保持，首轮 F-free | observation_gain_train.py | verified | 训练入口的输入与损失 |
| D6 | 第一轮问题 1 | 残差、求解、先验端、观测端四组，同预算、增益组同参数数和同编辑量读出 | observation_gain_source.py | implemented | 八行冻结记录 |
| D7 | 第一轮问题 2 | 同权重关增益、固定实系数等 RMS、逐阶段方向剂量、同包误改 | observation_gain_source.py | implemented | 源 V 读出与独立评分 |
| D8 | 第一轮问题 3 | 固定估计作用换已知扰动、固定扰动换已知作用 | observation_gain_train.py、observation_gain_source.py | implemented | 互斥留出源 U 模拟反事实 |
| D9 | 源筛查 | 两侧各五个源 RX，Clean 与两个困难场景，源 V 独立评分 | observation_gain_source.py | implemented | 同包强参照、共同错包、RX/TX/日期与配对区间 |
| D10 | 正式验收 | 双侧源筛查通过后三种子七景 truth-last，对应预注册非劣界 | 实验报告 | deferred | 取决于首轮双侧筛查 |
| D11 | 后续可选 | 冻结识别器指导匹配消融 | 实验报告 | deferred | 报告指定首轮 F-free |
| D12 | 用户补充并行发布 | 固定配方并行比较基本观测端、学习方差、相干方向三版，加三类对照 | observation_gain_source.py | implemented | 每侧 6 行，单次归档发布，三候选分别核对双侧晋级 |
