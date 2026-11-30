# DURA 观测算子的实数频响校准

WiSig 14-7 的已冻结同包结果显示，保相位与原学习增益的事后逐包选择覆盖上限为 407/600，DURA v1 为 408/600。新的假设是先校准观测算子的频响，改变全 IQ 空间的物理求解，扩展此前输出修正的可恢复范围。 [上一轮同包结果](SHARED_PHASE_PRESERVING_GAIN_20261130.md#固定训练与独立评分)

## 共同物理更新

以同合同冻结 R07/R17 的观测算子为基座。根据当前 IQ、两路冻结恢复经过该算子的预测、观测残差和噪声方差，网络输出 16 带正实数增益并插值到每个频点。它把 DURA 观测算子改为“原算子后接实增益滤波”，伴随算子采用相反次序。实增益范围 0.5 至 2，初始化为 1。LoRa 分块 1,024 点，WiSig 分块 256 点。对同一固定锚点分别用原算子和校准算子各解两步共轭梯度 MAP，将两个全波形解的差加回固定锚点。此差的 RMS 上限为锚点的 20%。初始化复现原强锚点。LoRa 锚点为原生实增益，另一条合法信号是本数据集 R17。WiSig 锚点为合法源选 R17，另一条是本数据集源 U 实增益。R46 和 R65 的实验登记分别披露了祖先的人工选择发生在正式结果曝光之后，当前 DURA v1 继续仅作评分对照。 [WiSig 来源规则与合法祖先](SHARED_WISIG_TEACHER_ELIGIBILITY_20261130.md)

新增模型从零初始化在同一合法源 U 中独立训练。LoRa 使用 2,400 包、WiSig 使用 3,600 包，复用上一轮源 Full 模拟配方，模拟种子 2026113083，模型种子 2026113107。用原 W24 E104 或 Tri-SIG-TIME SSL F0 default-head 对源 clean 产生最高概率至少 0.95 的伪标签。损失复用锚点保持、原错样本修复、波形误差和改动能量，并增加权重 0.15 的源配对观测误差。干净物理源信号只作为损失参考，部署不读。固定 700 步 AdamW，批量 8/32，学习率 3e-4 衰减至 3e-5，权重衰减 1e-4。源训练缓存冻结算子系数和原 MAP 读出。无 TX、源 V、目标或目标统计的训练访问。

## 固定目标面板

LoRa 选原登记覆盖完整的下一台接收机 `pluto_2`，固定盲位置 1000–1599。WiSig 使用 Main `cross_rx` 中固定抽取的 7,200 个盲包，种子 2026113107。排除已知开发和测速位置、本线程前三个冻结盲池与四个已登记的 14-7 旧面板。按相同 fixed receiver 14-7 比较原 DURA 对照，独立评分侧只在双侧盲预测固定后取该接收机的前 600 包。目标历史曝光范围保持披露。两侧分别以 600 包评分 clean、低城区、复用匹配直通、R17、实增益和 DURA／LoRa R69 适配；低城区每个固定半区每项净增至少 3 包，clean 至多净少 3 包。

独立运行 `20261130-phase1-shared-observation-action-gain-s2026113107-r01` 使用 N607 GPU 7，先完成真实 checkpoint 无查询检查和双侧源训练，再固定预测。数据来源不符、权重错误、非有限、输出冲突、资源不足或预测／评分覆盖不足按技术停止。保留完整同包与分组分析，双侧门槛均通过才扩展正式七景。

## 固定训练与独立评分

两侧均完成新增增益模型的固定 700 步。LoRa 2,400 和 WiSig 3,600 个源物理位置复核与前一源配方逐项相同，接受 clean 伪标签的源包分别为 2,194 和 3,463。实际新增参数均为 1,785。LoRa 与 WiSig 含回放的训练耗时为 211.14 和 95.72 秒，其中回放准备为 126.32 和 31.54 秒。CUDA 峰值分配为 2,561,589,248 和 155,447,808 字节。批量低城区推理含候选和直通默认头，每包为 15.37 和 1.89 ms。 [LoRa 训练记录](E:/type10-7/local_artifacts/20261130-phase1-shared-observation-action-gain-s2026113107-r01/source/lora/fit.json) · [WiSig 训练记录](E:/type10-7/local_artifacts/20261130-phase1-shared-observation-action-gain-s2026113107-r01/source/wisig/fit.json) · [LoRa 权重](E:/type10-7/local_artifacts/20261130-phase1-shared-observation-action-gain-s2026113107-r01/source/lora/gain.pt) · [WiSig 权重](E:/type10-7/local_artifacts/20261130-phase1-shared-observation-action-gain-s2026113107-r01/source/wisig/gain.pt)

盲预测核对了与匹配直通的逐包一致性。LoRa 600 包和 WiSig 7,200 包的 clean 与低城区预测全冻结后，独立进程各评分 600 个登记接收机包。WiSig 盲 ID 与本线程前三轮没有重叠。 [冻结状态](E:/type10-7/local_artifacts/20261130-phase1-shared-observation-action-gain-s2026113107-r01/frozen/state.json)

| 数据集和场景 | 直通 | R17 | 实增益 | DURA 或适配 R69 | 观测实增益 |
|---|---:|---:|---:|---:|---:|
| LoRa clean | 540 | 538 | 539 | 540 | 540 |
| LoRa 低城区 | 279 | 177 | 375 | 278 | 376 |
| WiSig clean | 521 | 519 | 518 | 524 | 518 |
| WiSig 低城区 | 288 | 379 | 238 | 404 | 380 |

| 场景和对照 | 改对 | 改错 | 净增包数 | 两半净增 | 95% 配对区间（包） |
|---|---:|---:|---:|---:|---|
| LoRa 低城区对实增益 | 1 | 0 | +1 | 0、+1 | 0 至 +3 |
| LoRa clean 对实增益 | 1 | 0 | +1 | +1、0 | 0 至 +3 |
| WiSig 低城区对 R17 | 6 | 5 | +1 | +4、−3 | −6 至 +8 |
| WiSig 低城区对 DURA v1 | 51 | 75 | −24 | −18、−6 | −46 至 −2 |
| WiSig clean 对 DURA v1 | 1 | 7 | −6 | −6、0 | −12 至 −1 |

LoRa 相对原生实增益的两个场景都由标签索引 8 净增 1 包，各组无改错。低城区仍未达到两个固定半区各净增 3 包。WiSig 相对 DURA v1 的低城区和 clean 分别低 4.00 和 1.00 个百分点。低城区损失较多的是标签索引 1 与 3，分别少 16/93 与 17/89 包，三日期净值为 +1、−11、−14。WiSig 相对 R17 仅小幅变化，当前固定观测算子校准保留了多数锚点决策，在 14-7 仍存在明确恢复差距。两侧均未扩展正式七景。 [LoRa 完整配对和分组](E:/type10-7/local_artifacts/20261130-phase1-shared-observation-action-gain-s2026113107-r01/score/lora/scores.json) · [WiSig 完整配对和分组](E:/type10-7/local_artifacts/20261130-phase1-shared-observation-action-gain-s2026113107-r01/score/wisig/scores.json)
