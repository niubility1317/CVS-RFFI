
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

## 按机制修复后的结果

[逐阶段 Clean 先验试验](../../automation_reports/CV-SincNet/20261205-phase1-clean-trajectory-lora-wisig-s2026120541-r05/report.md)和[同权重 Clean 诊断](../../automation_reports/CV-SincNet/20261206-diagnostic-clean-solver-lora-wisig-s2026120541-r06/report.md)定位到先验编辑及虚假观测扰动。[Clean 扰动抑制试验](../../automation_reports/CV-SincNet/20261206-phase1-clean-noise-lora-wisig-s2026120541-r07/report.md)将 LoRa 当前两阶段共享方法的 Clean 提至 91.50%、低城区提至 46.33%。同配方 WiSig 的 Clean 为 98.67%、低城区为 58.17%。两侧均未触发正式晋级。

[方向与剂量反事实](../../automation_reports/CV-SincNet/20261206-diagnostic-noise-direction-dose-lora-wisig-s2026120541-r08/report.md)固定了完整学习路径各阶段的互补量。权重 64 时仅换真噪声方向，低城区 LoRa 和 WiSig 分别增加 6 和 2 个原 Clean 代理匹配。WiSig 使用完整真噪声只比直通多 1 个匹配，当前求解响应的收益仍有限。

[可编辑前向图](../figures/shared-iq-restorer-forward.svg)对应基本观测端及 Clean 损失变体。两侧的权重独立，部署调用同一 `load_observation_restorer`。本地抽检已取回的四份权重通过原生长度、复数／双通道表示一致及 FP32 单包／批量容差。LoRa 的最大单包／批量绝对差是 2.38×10⁻⁴，WiSig 为 2.57×10⁻⁶。

```python
from experiments.pamf_lora_main.observation_gain import load_observation_restorer

restorer = load_observation_restorer(checkpoint_path, device=received_iq.device)
restored_iq = restorer(received_iq)
```
