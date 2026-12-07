
# LoRa 与 WiSig 共享观测端实增益恢复

依据 2026-12-05 用户所附报告第五节。首轮单种子源域筛查。两侧共享结构和规则，分别从零训练。

| ID | 来源 | 验收项 | 位置 | 状态 | 证据或说明 |
|---|---|---|---|---|---|
| D1 | 第五节步骤 1 | 接近恒等、原生变长、包内上下文 | observation_gain.py | verified | 两种 IQ 表示、两种原生长度 |
| D2 | 第五节步骤 1、3 | 短复 FIR、相位、伴随、观测精度、两阶段求解 | observation_gain.py | verified | 伴随内积与线性系统 |
| D3 | 第五节步骤 2、3 | 从受扰残差学方向，实增益调量，校正同一状态的观测项 | observation_gain.py | verified | 观测端与先验端公式的匹配干预 |
| D4 | 第五节监督 | 源 U 同物理包、固定受扰信号、独立噪声，精确观测坐标噪声监督 | observation_gain_train.py | verified | 模拟器 trace、配对分解 |
| D5 | 第五节监督 | 同包恢复一致和 Clean 保持，首轮 F-free | observation_gain_train.py | verified | 训练入口的输入与损失 |
| D6 | 第一轮问题 1 | 残差、求解、先验端、观测端四组，同预算、增益组同参数数和同编辑量读出 | observation_gain_source.py | verified | 八行冻结记录 |
| D7 | 第一轮问题 2 | 同权重关增益、固定实系数等 RMS、逐阶段方向剂量、同包误改 | observation_gain_source.py | verified | 源 V 读出与独立评分 |
| D8 | 第一轮问题 3 | 固定估计作用换已知扰动、固定扰动换已知作用 | observation_gain_train.py、observation_gain_source.py | verified | 互斥留出源 U 模拟反事实 |
| D9 | 源筛查 | 两侧各五个源 RX，Clean 与两个困难场景，源 V 独立评分 | observation_gain_source.py | verified | 同包强参照、共同错包、RX/TX/日期与配对区间 |
| D10 | 正式验收 | 双侧源筛查通过后三种子七景 truth-last，对应预注册非劣界 | 实验报告 | deferred | 取决于首轮双侧筛查 |
| D11 | 后续可选 | 冻结识别器指导匹配消融 | 实验报告 | deferred | 报告指定首轮 F-free |
| D12 | 用户补充并行发布 | 固定配方并行比较基本观测端、学习方差、相干方向三版，加三类对照 | observation_gain_source.py | verified | 每侧 6 行，单次归档发布，三候选分别核对双侧晋级 |

## 基本观测端候选前向

观测域残差和扰动保持在同一实收坐标。七抽头复 FIR、相位和时移组成逐包接收算子。模型使用同一算子的伴随。实增益上限为 1，符号由 `tanh` 学得，每频点乘在预测扰动的复数频谱上。两个阶段共享编码和更新参数。

```mermaid
flowchart LR
    Y["当包实收 IQ y"] --> B["粗恢复与接收作用估计"]
    B --> X["当前恢复状态 xₖ"]
    B --> A["复 FIR、相位和时移 A"]
    Y --> E["观测残差 eₖ = y − A(xₖ)"]
    A --> E
    X --> E
    E --> C["共享编码器"]
    Y --> C
    C --> N["扰动方向 × 有界实谱增益"]
    C --> P["时域先验 pₖ"]
    Y --> M["修正观测 y − n̂ₖ"]
    N --> M
    M --> S["两步共轭梯度求解"]
    A --> S
    P --> S
    S --> XN["新状态 xₖ₊₁"]
    XN -->|第一阶段后| X
    XN -->|第二阶段后| O["原生长度恢复 IQ"]
```

学习方差版对观测一致性项增加逐包权重。相干方向版把对齐的跨窗差分加入扰动方向。训练真噪声与真实模拟算子仅在合规源配对、冻结反事实中使用。

## 首轮源筛查结果

[r04 双侧独立评分](../../automation_reports/CV-SincNet/20261205-phase1-observation-gain-lora-wisig-s2026120541-r04/report.md)已完成。三个候选均未通过双侧晋级线，正式目标数据访问为零。实验用完整模型而无旧恢复器初始化。依据同权重先验和求解读出，下一轮只在训练中增加两次求解前先验的 Clean 保持损失，其余前向、预算、seed 和数据合同相同。

首轮四组从零训练，每侧各组使用 1,280 个本侧源 U 包、640 次有效更新和相同仿真配对。源 V 每侧每景 600 包，表中均为冻结默认头的准确率。同名 C、D 组参数量匹配。数据集内独立 truth-last 评分复用同一组物理包。

| 同预算组 | LoRa Clean | LoRa 低郊区 | LoRa 低城区 | WiSig Clean | WiSig 低郊区 | WiSig 低城区 |
|---|---:|---:|---:|---:|---:|---:|
| A 共享残差 | 48.33% | 44.00% | 35.83% | 98.67% | 82.83% | 57.50% |
| B 加物理求解 | 72.00% | 65.17% | 41.83% | 98.50% | 79.50% | 55.00% |
| C 实增益写入先验 | 49.67% | 50.17% | 36.00% | 98.67% | 82.00% | 55.50% |
| D 实增益写入观测 | 49.50% | 48.67% | 33.83% | 98.67% | 82.33% | 55.50% |

D 相对 C 的困难两景配对净差为 LoRa −1.83 个百分点（95% 区间 [−3.71，−0.08]），WiSig +0.17（[−0.58，+0.83]）。匹配最终编辑量后，依次为 −1.25（[−3.17，+0.58]）和 0.00（[−0.75，+0.75]）。这组结果说明此时将增益移动到观测端尚未取得双侧识别收益。

## 按机制修复后的结果

[逐阶段 Clean 先验试验](../../automation_reports/CV-SincNet/20261205-phase1-clean-trajectory-lora-wisig-s2026120541-r05/report.md)和[同权重 Clean 诊断](../../automation_reports/CV-SincNet/20261206-diagnostic-clean-solver-lora-wisig-s2026120541-r06/report.md)定位到先验编辑及虚假观测扰动。[Clean 扰动抑制试验](../../automation_reports/CV-SincNet/20261206-phase1-clean-noise-lora-wisig-s2026120541-r07/report.md)将 LoRa 当前两阶段共享方法的 Clean 提至 91.50%、低城区提至 46.33%。同配方 WiSig 的 Clean 为 98.67%、低城区为 58.17%。两侧均未触发正式晋级。

[方向与剂量反事实](../../automation_reports/CV-SincNet/20261206-diagnostic-noise-direction-dose-lora-wisig-s2026120541-r08/report.md)固定了完整学习路径各阶段的互补量。权重 64 时仅换真噪声方向，低城区 LoRa 和 WiSig 分别增加 6 和 2 个原 Clean 代理匹配。WiSig 使用完整真噪声只比直通多 1 个匹配，当前求解响应的收益仍有限。

[可编辑前向图](../figures/shared-iq-restorer-forward.svg)对应基本观测端及 Clean 损失变体。两侧的权重独立，部署调用同一 `load_observation_restorer`。本地抽检已取回的四份权重通过原生长度、复数／双通道表示一致及 FP32 单包／批量容差。LoRa 的最大单包／批量绝对差是 2.38×10⁻⁴，WiSig 为 2.57×10⁻⁶。

```python
from experiments.pamf_lora_main.observation_gain import load_observation_restorer

restorer = load_observation_restorer(checkpoint_path, device=received_iq.device)
restored_iq = restorer(received_iq)
```

## 当前性能证据

R27 的两侧同坐标读出沿用同一源 V 面板。低城区中，关闭相位或关闭相位求解坐标均未改变两侧正确数，LoRa 为 277／600，WiSig 为 351／600。这些是等权重读出，不构成新增训练证据。[R27 继承对照记录](../../automation_reports/CV-SincNet/20261205-phase1-observation-gain-lora-wisig-s2026120541-r04/report.md)

| 实验证据 | LoRa | WiSig | 当前结论 |
|---|---|---|---|
| R65 `spectral28` 正式七景，单种子 | 六类 Practical 平均 75.84%，本侧实增益 82.30%；低城区 50.27% 对 62.12% | 六类 Practical 平均 70.91%，本侧 DURA 79.38%；低城区 51.43% 对 68.81% | 用户授权单种子正式对照，两侧仍有差距 |
| R92 局部波形损失，权重 0.25／1.0 | 困难两景相对同侧匹配父版 +0.50／+0.67 个百分点 | 0.00／+0.08 个百分点 | 双侧均未触发晋级 |
| R94 冻结 R92 两版权重，关闭求解 | 困难两景 −3.25／−3.50 个百分点，配对区间均为负 | 0.00／+0.25 个百分点，配对区间均跨零 | 求解对 LoRa 有净识别贡献 |
| R94 固定实系数与学习频率增益，匹配最终编辑 RMS | 固定系数相对学习增益 −0.50／−0.58 个百分点 | −0.08／−0.17 个百分点 | 四组配对区间均跨零 |
| R95 两种反投影监督权重，困难两景相对同侧 R92 `local025` | −0.42／−0.17 个百分点 | 0.00／−0.17 个百分点 | 四组配对区间均跨零，均未晋级 |
| R98 两种冻结识别器指导权重，困难两景相对同侧 R92 `local025` | −0.17／−1.08 个百分点 | −0.17／−0.33 个百分点 | 四组配对区间均跨零，均未晋级 |

R94 将第一阶段的噪声写回置零后，第二阶段低城区残差变化的中位数约为 LoRa 原 IQ RMS 的 15.8% 至 16.3%，WiSig 为 8.55%。同一批输入和冻结权重验证了两条原生长度路径上均出现阶段间作用。学到的频率剂量尚无可靠的双侧净纠错证据。R95 将训练监督施加到每阶段求解实际使用的加权伴随项，使用本侧源 U 的模拟真噪声与同一接收算子和精度。主恢复器各自重新从零训练，模型前向仍沿用上图。[R94 逐阶段结果](../../automation_reports/CV-SincNet/20261206-diagnostic-local-coupling-lora-wisig-s2026120541-r94/report.md) · [R95 源域结果](../../automation_reports/CV-SincNet/20261206-phase1-normal-equation-noise-lora-wisig-s2026120541-r95/report.md)

R96 用同包同侧 R92 算子评价训练池外的噪声修正。低城区第二阶段的相对反投影误差中位数，LoRa 从 0.2707 降到 0.2531 和 0.2223，WiSig 从 0.7252 升到 0.7336 和 0.7340。两侧的源 V 识别均未获得可靠提升，说明这一训练约束尚未建立跨数据集共通的识别收益。[R96 留出包结果](../../automation_reports/CV-SincNet/20261206-diagnostic-normal-equation-lora-wisig-s2026120541-r96/report.md)

R97 固定现有扰动方向，用模拟真噪声分别拟合单个有界实系数和八个有界分频带系数。WiSig 低城区中，R92 第二阶段反投影误差中位数从 0.725 降至 0.697 和 0.689，冻结识别器的同包 Clean 判决一致性均为 37／60。完整模拟真噪声仍为 37／60，与原受扰的 38／60 接近。LoRa 低城区中，R95 较强监督版的判决一致性从 14／60 提至 16／60，换成同反投影剂量的真噪声方向后为 19／60，完整模拟噪声为 22／60。两侧尚未显示单靠系数重估可弥补识别差距。[R97 固定方向与剂量诊断](../../automation_reports/CV-SincNet/20261206-diagnostic-projected-gain-oracle-lora-wisig-s2026120541-r97/report.md)

R98 是独立授权的识别器指导消融。保留 R92 `local025` 的网络结构、源包与训练日程，各侧从零训练。用该侧冻结识别器输出原始 Clean 包的软标签，置信度至少 0.95 时才对两条受扰恢复波形施加 KL。两版指导损失权重为 0.25 和 1.0。LoRa 使用 W24 E104 原默认头，WiSig 使用 Tri-SIG-TIME SSL F0 原默认头。固定识别器仅参与本消融的源 U 指导及后续评分，主线 F-free 结果保留原有定义。[R98 协议与运行记录](../../automation_reports/CV-SincNet/20261206-phase1-shared-clean-teacher-lora-wisig-s2026120541-r98/report.md)

R98 的 0.25 版在 LoRa 源 V Clean 增加 7 个正确预测（+1.17 个百分点，95% 区间 [−0.17，+2.67]），两侧困难场景未出现可靠提升，均未达各自强对照。R99 各侧另抽 120 个训练池外物理包。LoRa 0.25 版保持了 120／120 个原 Clean 判决，匹配的 R92 为 116／120。低郊区同包 Clean 判决一致性从 112 升至 123／240，与直接识别受扰波形的计数相同。LoRa 低城区和 WiSig 两景都未观察到可靠的判决提升。指导训练的收益集中在 LoRa 的识别器保持与部分代理指标，尚未缩小双侧困难场景对强基线的差距。[R99 独立留出诊断](../../automation_reports/CV-SincNet/20261206-diagnostic-clean-teacher-holdout-lora-wisig-s2026120541-r99/report.md)

R65 实际覆盖 LoRa 30,000 包和 WiSig 168,000 包，各含 Clean 与六类 Practical，所有预测固定后独立评分。三种子正式矩阵仍未触发。逐景与分组见 [R65 单种子正式报告](../../automation_reports/CV-SincNet/20261206-phase1-r65-spectral28-formal-lora-wisig-s2026120541-r71/report.md) 和 [分组对照表](../../automation_reports/CV-SincNet/20261206-phase1-r65-spectral28-formal-lora-wisig-s2026120541-r71/subgroup_comparison.csv)。

R101 从 exact R100 的每侧 600 个源 V 中按五个 RX 各抽 24 包。精确接收算子进入原两阶段的残差和求解。低城区联合替换后，LoRa/WiSig 为 69/83 个正确包，直接使用同噪声与算子的独立正则反演均为 118／120。末端改用规范坐标仅使两侧各少 2 包。保留附加噪声时，独立反演仅各净修好 5 包。下一轮隔离求解预算与先验正则，保留两侧原生形状及源 V 同包评测。参见 [R101 源域精确算子报告](../../automation_reports/CV-SincNet/20261206-diagnostic-exact-source-v-operator-lora-wisig-s2026120541-r101/report.md)。

R102 固定 R92 权重并复用 R101 源 V。精确算子和扰动并用时，从观测权重 0.7／CG2 调为 12／CG12，两侧低城区净增加 37/33 包。相同调整在部署条件下仅 −2/+1 包，且 LoRa Clean 少 7 包。精确扰动恢复 LoRa Clean。下一轮优先修正接收算子的延时与幅度覆盖及 Clean 虚假扰动。见 [R102 源域求解消融](../../automation_reports/CV-SincNet/20261206-diagnostic-exact-source-v-solver-lora-wisig-s2026120541-r102/report.md)。

R103 各侧分别从零训练共享 33 抽头接收算子版本和带观测扰动预算版本。LoRa 低于 R92，WiSig 两困难景配对区间跨零，双侧均未晋级。LoRa bounded_noise 的 Clean 幅度中位数 1.141、完整接收前投影误差中位数 0.435%，暴露幅度头和滤波响应的比例补偿。后续优先归一化滤波响应，并用合法源 U 仿真信号直接监督整体幅度。见 [R103 双侧源域结果](../../automation_reports/CV-SincNet/20261206-phase1-shared-action-support-lora-wisig-s2026120541-r103/report.md)。

R104 对当包复合接收响应做 RMS 归一化，仅训练损失区分两版。只归一化使 LoRa Clean 幅度中位数从 1.139 到 0.991、正确数从 567 到 580／600，但低城区从 293 到 264／600。加入同侧仿真无附加噪声幅度监督未挽回困难两景；WiSig 两版对 R103 困难两景仅净增 2/1 包。双侧未晋级。下一轮用已知源作用对独立复数 IQ 探针的响应来约束估计形状。见 [R104 源域评分与共同前向](../../automation_reports/CV-SincNet/20261206-phase1-shared-gain-normalization-lora-wisig-s2026120541-r104/report.md)。

R105 各侧本地仿真 12,800 个原源 U 对逐点重放后加入独立复数探针。总损失权重相同时，正向＋伴随较仅正向的困难两景净增加 LoRa/WiSig 16/7 包，两个配对区间下界均大于零。LoRa 低城区相对 R104 净增 22 包，WiSig 同景正确数相同，两侧仍未晋级。LoRa 的预测扰动剂量偏小，WiSig 的噪声方向一致性低于 R92；后续在冻结权重和相同观测上隔离方向与剂量。见 [R105 探针与扰动方向结果](../../automation_reports/CV-SincNet/20261206-phase1-shared-operator-probes-lora-wisig-s2026120541-r105/report.md)。

R106 两侧均完整重放冻结 R105 的原始 600 包。低城区原求解条件下，真实方向在等 RMS 时使 LoRa/WiSig 从 286/365 到 320/382；仅真剂量为 287/364，联合为 371/408。压力求解中联合为 506/422，WiSig 仍低于强对照 511。匹配反事实支持优先监督求解实际看到的扰动方向。见 [R106 逐景方向与剂量反事实](../../automation_reports/CV-SincNet/20261206-diagnostic-source-v-noise-axes-lora-wisig-s2026120541-r106/report.md)。

R107 在观测反投影坐标监督共享扰动方向。WiSig 全投影版相对 R105 的第一阶段方向余弦从 0.522 到 0.574，困难两景仍净少 11 包；混合版在 LoRa／WiSig 的配对区间均跨零。各侧 R107 均未晋级。见 [R107 两侧独立评分](../../automation_reports/CV-SincNet/20261206-phase1-shared-projected-direction-lora-wisig-s2026120541-r107/report.md)。

R108 保留 R107 混合方向损失，把一半复数误差改为固定当前方向的幅度约束。相对 R107，观测坐标与反投影坐标在 LoRa 困难两景净增 2／0 包，在 WiSig 净变化 −7／−1 包，四个配对区间均跨零。两侧未晋级。下一轮优先定位算子估计与求解的耦合。见 [R108 双侧源域评分和分组](../../automation_reports/CV-SincNet/20261206-phase1-shared-conditional-dose-lora-wisig-s2026120541-r108/report.md)。

R110 复用 R109 已冻结的 WiSig 判决，修复并补齐 LoRa 原生受扰探针。两侧与 R101 的物理 ID、RX、日期一致。低城区固定真实附加噪声，完整精确算子把求解权重／步数由 0.7／2 提到 12／12，使 LoRa 从 69 到 106、WiSig 从 85 到 115，均为 120 包。压力设置将传播卷积核平稳化后两侧净差均为 0；去镜像时 LoRa 净增 1、WiSig 判决逐包相同。WiSig 在相同压力条件下，精确算子较学习算子净增 25 包。下一轮优先定位接收主响应的估计误差与求解的相互作用。见 [R110 算子与求解诊断](../../automation_reports/CV-SincNet/20261206-diagnostic-source-v-action-components-lora-wisig-s2026120541-r110/report.md)。

R111 把 R105 的直接伴随探针改为求解探针，比较主恢复观测权重 0.7 和 3，同时保持 CG2。相对 R105，权重 0.7 在 LoRa／WiSig 两困难景净少 5／3 包，权重 3 净少 29／1 包。权重 3 相对 0.7 在 LoRa 净少 24 包、WiSig 净增 2 包。双侧未晋级。见 [R111 双侧逐景独立评分](../../automation_reports/CV-SincNet/20261206-phase1-shared-solver-probe-lora-wisig-s2026120541-r111/report.md)。

R112 固定 R110 同包、真噪声和 12/CG12，校准学习算子的输出侧相位、时移与复数滤波。WiSig 低城区短滤波联合从 90 到 104／120，净增 14 包，配对区间 +4.17 至 +19.17 个百分点；LoRa 从 101 到 56。两侧留出探针相对误差均下降，识别效用分化。见 [R112 固定主响应分解](../../automation_reports/CV-SincNet/20261206-diagnostic-source-v-response-calibration-lora-wisig-s2026120541-r112/report.md)。

R113 沿用 R112 的同包真噪声、冻结权重和 12/CG12。LoRa 增加线性相位后从静态九抽头的 56 到 75 包，分窗时移后到 80 包，仍低于学习算子的 101 包。低城区留出探针中位误差从 0.977 到 0.029。WiSig 三景判决与静态九抽头逐包相同。见 [R113 相位漂移与分窗实验](../../automation_reports/CV-SincNet/20261206-diagnostic-source-v-response-drift-lora-wisig-s2026120541-r113/report.md)。

R114 用本侧仿真无附加噪声观测辅助求解，规范源 IQ 作为目标，主恢复两版均为 0.7/CG2。LoRa 联合先验版 Clean 相对 R105 净增 9 包且无新增误判，困难两景两版均净少 1 包；WiSig 截断先验在困难两景净增 6 包，区间跨零。双侧均未晋级。见 [R114 真实源信号双侧评分](../../automation_reports/CV-SincNet/20261206-phase1-shared-source-signal-solve-lora-wisig-s2026120541-r114/report.md)。

R115 两阶段使用同一 16 带方差头重估平均为 1 的观测精度。相比用注入噪声监督，余噪声目标让 WiSig 第二阶段分频带 MAE 从 0.506 到 0.349，困难两景却净少 4 包，LoRa 净差 0。相对 R105 两版均无可靠增益，两侧均未晋级。见 [R115 双侧逐景与频带诊断](../../automation_reports/CV-SincNet/20261206-phase1-shared-spectral-reliability-lora-wisig-s2026120541-r115/report.md)。

R116 将有符号实增益直接作用于当前状态的物理残差。全包版对 R105 困难两景净增 LoRa 8 包、WiSig 0 包，分窗版净变 +2／−5 包，四组区间均跨零。LoRa 全包版 Clean 560／600。两版均未晋级。见 [R116 双侧逐景与物理残差实增益诊断](../../automation_reports/CV-SincNet/20261206-phase1-shared-innovation-gain-lora-wisig-s2026120541-r116/report.md)。

R117 将实增益置于 DURA 法方程的先验残差右端。同权重关停相比，分窗版在 LoRa 困难两景净增 18 包（95% 区间 +0.33 至 +2.75 个百分点），WiSig 净少 5 包。WiSig 分窗较等剂量固定增益净增 6 包，仍低于关停。两版均未晋级。见 [R117 双侧逐景与同权重消融](../../automation_reports/CV-SincNet/20261206-phase1-shared-proximal-gain-lora-wisig-s2026120541-r117/report.md)。

R118 对分窗增益增加剩余扰动监督。伴随域较观测域在 LoRa／WiSig 困难两景净增 13／2 包，仅 LoRa 配对区间下界大于零。相对原 R117 分窗净增 3／1 包，区间均跨零。低城区余噪声下降，但两版均未晋级。见 [R118 双侧逐景与余扰动监督](../../automation_reports/CV-SincNet/20261206-phase1-shared-gain-residual-lora-wisig-s2026120541-r118/report.md)。

R119 在双方各 120 个相同源 V 包上固定 R118 伴随域权重。低城区有界实投影相对学习版净增 LoRa／WiSig 3／1 包，等剂量真实方向净增 5／1 包，原预算直接换精确噪声两侧都净增 11 包。压力预算固定真噪声后，用真算子比学习算子净增 22／25 包，得到 108／116 个正确包。LoRa Clean 在学习算子下随压力预算从 112 降到 98 包，换精确算子可回至 118。见 [R119 方向、剂量和接收作用诊断](../../automation_reports/CV-SincNet/20261206-diagnostic-source-v-residual-oracle-lora-wisig-s2026120541-r119/report.md)。

R120 在 R118 上校准带权正规算子的两个能量和交叉项，各阶段 CG4。强档相对 R118 困难两景净变 LoRa +3、WiSig 0 包，区间均跨零。固定强档权重，观测权重 3.0 相对 0.7 的 LoRa 低城区净增 15 包，Clean 净少 9 包。两档均未晋级。见 [R120 加权校准与求解强度消融](../../automation_reports/CV-SincNet/20261206-phase1-shared-solver-gram-lora-wisig-s2026120541-r120/report.md)。

R121 在训练池外的配对源 IQ 上复核 R120。低城区基础档的二维加权 Gram 损失均值相对 R118 在 LoRa 由 4.2768 降至 0.3283、WiSig 由 0.5318 降至 0.3339，配对差值区间均低于零，均值主要受尾部影响。较强档 WiSig 的区间跨零。该校准尚未带来双侧稳定识别收益。见 [R121 不读取标签的算子测量](../../automation_reports/CV-SincNet/20261206-diagnostic-source-v-solver-gram-lora-wisig-s2026120541-r121/report.md)。

R122 两版在每阶段预测 0.15 至 3.0 的观测权重，在同权重下完成固定 0.7/3.0 反事实。低城区第一阶段中位数为 LoRa 0.153／0.155、WiSig 0.176／0.194。WiSig 两版困难两景较固定 0.7 均净少 10 包，有辅助版较 R120 再净少 7 包。两版均未晋级。见 [R122 自适应求解与固定剂量消融](../../automation_reports/CV-SincNet/20261206-phase1-shared-adaptive-solve-lora-wisig-s2026120541-r122/report.md)。

R123 D7／D9。等量同相对照在六个数据集与场景组合的两个阶段均为 600／600 包等量且无回退。引入正交后，LoRa 低郊区净少 6 包，WiSig 三景逐包正误一致。两版未晋级。见 [R123 时频方向与等剂量正交消融](../../automation_reports/CV-SincNet/20261206-phase1-shared-tf-direction-lora-wisig-s2026120541-r123/report.md)。

R125 D7／D9。训练端用实际四步 CG 的解校准时频增益或完整扰动项，两侧各 1,280 步。LoRa 联合版较同权重关停净增 14 包，WiSig 净少 2 包。两版均未晋级。见 [R123 时频方向与等剂量正交消融](../../automation_reports/CV-SincNet/20261206-phase1-shared-solve-disturbance-lora-wisig-s2026120541-r125/report.md)。

R127 D7／D9。上下文残差作为真实扰动提议进入实增益与求解。同权重关停定位 LoRa Clean 的大部分误改与上下文路径有关。只读源域幅度复核发现训练 Clean RMS 1.000，相同 LoRa 合同的源 V Clean 中位 RMS 0.0232。见 [R123 时频方向与等剂量正交消融](../../automation_reports/CV-SincNet/20261207-phase1-shared-context-disturbance-lora-wisig-s2026120541-r127/report.md)。

R128 D7／D9。同步局部 RMS 保持盲点样本隔离，Clean 幅度复核验证 LoRa 的缩放差归至 8e−8 以下。LoRa Clean 相对 R127 回升 333／383 包，两侧仍未通过强对照晋级。见 [R123 时频方向与等剂量正交消融](../../automation_reports/CV-SincNet/20261207-phase1-shared-context-scale-lora-wisig-s2026120541-r128/report.md)。

R130 D7／D9。固定 0.7 的正规方程和四步 CG，学习完成更新的写回步长；LoRa Clean 回升 22／21 包，低城区系数中位数 0.075／0.092。跨域困难两景相对 R128 的区间均跨零，双侧未晋级。见 [R123 时频方向与等剂量正交消融](../../automation_reports/CV-SincNet/20261207-phase1-shared-solver-relaxation-lora-wisig-s2026120541-r130/report.md)。

R132 D7／D9。时频相干改变共用接收算子，WiSig 同权重接收条件净增 18 包，LoRa 同权重低城区净少 25 包。两侧方向收益分化，保留源域负结果。见 [R123 时频方向与等剂量正交消融](../../automation_reports/CV-SincNet/20261207-phase1-shared-receiver-context-lora-wisig-s2026120541-r132/report.md)。

R171 固定实际接收算子，独立交叉精确减扰和归零名义剩余方差。LoRa 低城区固定原方差的减扰净增 269 包，减扰后归零方差额外净增 2 包。WiSig 对应净增 82 和 73 包，配对交互 +91 包，95% 区间 +11.17 至 +19.33 个百分点。支持在下一版用同一规则估计实际写回之后的剩余误差，再决定反演权重。这组源域反事实的模拟器信息不进入正式推理。R172 继续以两档固定岭参数检验纯 IQ 前向。
见 [R171 源域完整分析](../../automation_reports/CV-SincNet/20261207-diagnostic-source-v-physical-noise-precision-lora-wisig-s2026120541-r171/report.md)。

R176 对已冻结 R172 0.05 在同包源 V 交叉替换实际扰动与物理求解算子。首阶段实际减扰先于算子替换，两侧剂量和减扰差异 p90 均为零。低城区四格正确数为 LoRa 130／112／100／552、WiSig 343／406／350／565；两侧同包交互均为正。LoRa Clean 学习算子的作用误差中位数为实收 RMS 的 51.74%。联合精确条件为合法源域反事实。 [R176 各阶段与逐景配对证据](../../automation_reports/CV-SincNet/20261207-diagnostic-source-v-physical-inverse-inputs-lora-wisig-s2026120541-r176/report.md)。
