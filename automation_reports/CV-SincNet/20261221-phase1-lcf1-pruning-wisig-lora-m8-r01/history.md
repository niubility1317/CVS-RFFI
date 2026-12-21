# LCF1 研发路线与压缩依据

**LCF1 的核心是用冻结基底稳住波形，再用连续时域残差补回局部细节。** R149 首次得到这个读出，R150 换种子后仍出现 WiSig 增益和 LoRa 损失。压缩要回答两个问题。原版为研究对照多算了哪些东西？去掉有实际判别作用的模块后，轻量网络能否同时保住两侧身份？

[剪枝结果](overview.md) · [交互比较](compare.html) · [首轮预登记](report.md) · [原版逐景数据](../20261219-phase1-iq-local-fusion-wisig-lora-m128-r149/all-scenes.csv) · [原版完整报告](../20261219-phase1-iq-local-fusion-wisig-lora-m128-r149/overview.md) · [原版网络](https://github.com/niubility1317/CVS-RFFI/blob/f588beb414ad0f9929c2d5798083a65037fe4d89/experiments/iq_joint/local_fusion.py) · [剪枝实现](https://github.com/niubility1317/CVS-RFFI/blob/f588beb414ad0f9929c2d5798083a65037fe4d89/experiments/iq_joint/lcf_prune.py)

## 1. 版本和比较对象

LCF1 是 R149 的第 2 个固定输出。该轮预先指定的主方案是 LCF59。LCF1 与 LCF0 至 LCF7 共用同一套生成器参数。现在按用户指定单独对 LCF1 压缩。原版代码为 `867a61ac899f335a174198594136de2d29f7e366`，权重在 R149 运行目录下的 `{wisig,lora}/LCF1/final.pt`，模型种子为 2026124201。完整来源和物理划分见[原登记](../20261219-phase1-iq-local-fusion-wisig-lora-m128-r149/experiment.json)。

同一算法分别处理 WiSig Main 和 LoRa Full。前者每包 256 个复采样点，识别器为三视图 E50，后者为 8,192 点，识别器为六段 E112。各侧独立训练、归一化、选取源包并冻结权重。部署恢复器只接收一包 IQ。训练用本侧的模拟配对和冻结 PAMF，评分用独立的真实发射机标签。

比较沿用已用于研发的固定 20% 面板。WiSig 每景 33,600 包，含跨接收机 25,200 包和跨接收机与日期 8,400 包。LoRa 每景 15 台接收机各 400 包。六景共享同一批物理包，分别计 201,600 和 36,000 次判定。两侧等权是两项六景准确率的算术平均，干净包单列。

| 方法 | WiSig 六景 | LoRa 六景 | 两侧等权 | WiSig 干净 | LoRa 干净 |
|---|---:|---:|---:|---:|---:|
| 受扰直接识别 | 71.0025% | 71.5806% | 71.2915% | 86.5714% | 94.8333% |
| PDV4，冻结基底 | 78.4162% | 79.2500% | 78.8331% | 86.9762% | 95.5500% |
| LCF1，时域单路 | **78.9757%** | 78.9361% | **78.9559%** | 86.7917% | 95.5000% |
| LCF3，同权重固定半量 | 78.5491% | 79.2028% | 78.8759% | 86.9077% | 95.5000% |
| LCF11，学习局部融合 | 78.5933% | 79.1361% | 78.8647% | 86.9048% | 95.5000% |
| LCF59，原主方案 | 78.2173% | 79.1278% | 78.6725% | 86.9613% | 95.4667% |

相对直通，LCF1 在两侧分别多判对 16,074 和 2,648 次。相对已有基底 PDV4，净变化缩小到 +1,128 和 −113 次。前一组数字衡量整条恢复链，后一组才能衡量新增修正的贡献。按接收机整组配对重采样，LCF1 相对 PDV4 的等权增量为 +0.1228 个百分点，95% 区间为 −0.2231 至 +0.5118。该结果来自多版本探索，区间仅反映现有接收机差异。

## 2. 路线如何走到 LCF1

早期问题是怎样让两种不同体制的信号共用一套恢复算法。WiSig 的同步误差和 LoRa 的局部参考响应都能影响身份识别。先固定相同的任务接口和本侧原生读出，再在各自数据上学习如何改动波形，才能检验方法能否跨体制复用。下表按研究问题串联关键对照。每行的比较对象不同，数值不作跨轮累加。

| 研发阶段 | 做了什么 | 决定下一步的证据 |
|---|---|---|
| [R35 物理配对](../20261215-phase1-iq-physical-rx-wisig-m24-r35/comparison.md)、[R37 可观察质量](../20261216-phase1-iq-observable-n5-wisig-lora-m16-r37/comparison.md) | 纠正物理接收机配对。每侧在本域的地面包上生成受扰观测，监督同包修正 | O7 对 N5 分别提高 0.3259 和 0.0361 个百分点。LoRa 只有 13 次净增，后续必须追踪每一次纠回和误伤 |
| [R60 反演](../20261217-phase1-iq-cycle-posterior-wisig-lora-m8-r60/comparison.md) 至 [R64 联合校准](../20261217-phase1-iq-packet-metric-wisig-lora-m8-r64/overview.md) | 比较时延多径反演、观测一致性、相位与双域关系，给每包留下多个候选 | PM1 对 O7 的等权增量为 0.5014 个百分点，WiSig 的增益集中在两个城市场景 |
| [R69 保留原修正](../20261217-phase1-iq-supported-repair-wisig-lora-m16-r69/comparison.md) 至 [R81 局部步长](../20261217-phase1-iq-local-action-wisig-lora-m32-r81/overview.md) | 学习何时保留已有修正，分别测局部编辑和频谱编辑的收益 | [TC1](../20261217-phase1-iq-temporal-critic-wisig-lora-m22-r72/overview.md) 达到 77.6275% 和 78.8333%。后续局部步长提高了 WiSig，LoRa 仍受误伤限制 |
| [R87 分支干预](../20261217-phase1-iq-branch-impact-wisig-lora-m26-r87/overview.md) 至 [R92 噪声响应](../20261217-phase1-iq-noise-response-wisig-lora-m32-r92/overview.md) | 对齐两类修正，用同一信道不同噪声训练逐采样点的修正。SFD11 保留配对分支 | [SFD11 首次结果](../20261217-phase1-iq-sample-sensitivity-wisig-lora-m24-r89/overview.md) 对固定平均 BIP12 分别净增 156 和 −1 次。单纯降低去噪误差仍可能损伤身份 |
| [R96 方向学习](../20261218-phase1-iq-direction-student-wisig-lora-m32-r96/overview.md) 至 [R100 纠回与误伤](../20261218-phase1-iq-signed-risk-wisig-lora-m32-r100/overview.md) | 由多个方向生成候选，分别预测纠回、误伤并比较相反方向 | SRK1 达到 78.2718% 和 79.0111%。较 SFD11 各多对 1,085 和 7 次。该层依赖多个方向网络 |
| [R114 细节移植](../20261218-phase1-iq-native-detail-wisig-lora-m48-r114/overview.md) 至 [R123 双噪声](../20261218-phase1-iq-twin-policy-wisig-lora-m64-r123/overview.md) | 从受扰包提取局部细节，比较[多种步长](../20261218-phase1-iq-step-response-wisig-lora-m48-r117/overview.md)与[时频联合动作](../20261218-phase1-iq-joint-response-wisig-lora-m64-r120/overview.md)，再检查不同噪声下的收益 | 同样幅度和方向对不同包有不同后果。联合动作扩大可纠回范围，选错动作也增加误伤 |
| [R127 状态估计](../20261218-phase1-iq-anchor-state-wisig-lora-m64-r127/overview.md) 至 [R129 三种子复验](../20261219-phase1-iq-diversity-repeats-wisig-lora-m160-r129/overview.md) | 将纠回与误伤分开估计，增加源物理包覆盖。用[PDV4](../20261219-phase1-iq-packet-diversity-wisig-lora-m64-r128/overview.md) 作后续固定起点 | 三次训练中 PDV4 均在两侧超过同种子的 AST18。复验均值为 78.4223% 和 79.2306%，本次继承的是第 1 节所列的单次权重 |
| [R141 连续复残差](../20261219-phase1-iq-complex-wave-wisig-lora-m48-r141/overview.md) 至 [R148 配对分工](../20261219-phase1-iq-direct-paired-wisig-lora-m128-r148/overview.md) | 频域预测相对稳定的修正，时域预测局部修正，增加显式波形保护与独立的收益校准 | [R144 多路径](../20261219-phase1-iq-native-pair-wisig-lora-m96-r144/overview.md)显示不同候选可以互补。R148 的 64 个输出仍无一同时超过两侧基底，促使 R149 单独检查各支路 |
| [R149 固定半量与局部融合](../20261219-phase1-iq-local-fusion-wisig-lora-m128-r149/overview.md)、[R150 换种子](../20261219-phase1-iq-peak-margin-wisig-lora-m128-r150/overview.md) | 在同一生成器上分别读出单路、相加和融合波形 | LCF1 与 CPK1 在 WiSig 分别多对 1,128 和 652 次，在 LoRa 分别少对 113 和 81 次。两次都看到同方向的得失 |

## 3. 如何复现时域读出

1. **构造配对。** 每侧取 R148 缓存的 4,800 个生成训练包，每包 18 条模拟信道，每条信道配两份噪声。每步用 36 对受扰观测与两个干净控制。另有 1,200 个包训练候选选择器、600 个包校准、300 个包仅用于留出诊断。后两种选择操作不参与 LCF1 的输出。
2. **固定基底。** R128 的 PDV0 末步权重按 PDV4 规则执行，得到基底波形。基底中包含既有的配对噪声修正、SRK1 正反方向判断与 PDV4 局部动作决策。每次新增网络都叠在已有处理上，因此末端小型修正器只占完整模型的一小部分。
3. **同时学习两种残差。** 对齐接收波形与基底，构造局部幅度、相位、差分等输入。频谱支路以 64 点窗、32 点步幅提取频谱条件，时域支路用膨胀率 1、4、16、64 的卷积建模局部结构。通过同一信道的无新增噪声观测区分信道误差和噪声影响。对修正做正则化投影，抑制整体复增益、镜像、三次项与相位斜坡方向。
4. **训练与读出分开看。** 训练时两路残差各取一半相加，用波形误差、分工约束、局部噪声水平、冻结 PAMF 的伪类间隔、已正确判断保护和类别偏移约束联合学习。AdamW 训练 2,400 步，学习率从 0.0002 余弦降至 0.00001。LCF1 的输出是基底加完整时域残差。频域编码仍为时域系数提供条件，频域合成波形、三个选择头与校准查表均不影响这个固定读出。

[训练目标](https://github.com/niubility1317/CVS-RFFI/blob/f588beb414ad0f9929c2d5798083a65037fe4d89/experiments/iq_joint/local_fusion_run.py) · [时域与频谱生成](https://github.com/niubility1317/CVS-RFFI/blob/f588beb414ad0f9929c2d5798083a65037fe4d89/experiments/iq_joint/complex_wave.py) · [受保护方向](https://github.com/niubility1317/CVS-RFFI/blob/f588beb414ad0f9929c2d5798083a65037fe4d89/experiments/iq_joint/direct_paired.py) · [PDV4 选择规则](https://github.com/niubility1317/CVS-RFFI/blob/f588beb414ad0f9929c2d5798083a65037fe4d89/experiments/iq_joint/packet_diversity.py)

## 4. 哪些改动值得保留

### WiSig 的增量集中在少数类别和较容易的环境

| 场景 | WiSig 原版 | 相对 PDV4 净正确数 | LoRa 原版 | 相对 PDV4 净正确数 |
|---|---:|---:|---:|---:|
| 干净 | 86.7917% | −62 | 95.5000% | −3 |
| 郊区高 | 83.9881% | +288 | 91.9833% | −3 |
| 郊区中 | 82.2232% | +250 | 85.6667% | −14 |
| 郊区低 | 80.9702% | +238 | 81.0500% | −19 |
| 城市高 | 82.5030% | +271 | 88.2500% | −4 |
| 城市中 | 75.5179% | +81 | 70.0667% | −56 |
| 城市低 | 68.6518% | 0 | 56.6000% | −17 |

WiSig 总计纠回 3,195 次、误伤 2,067 次。真实 TX1 净增 2,053 次，其余五类合计少对 925 次。低城市纠回 519 次，又误伤 519 次。总分和低城市的结论因此不同。下一步应在合法源域按伪类、两次噪声及原判断的稳定度分组，考察修正造成的损失。测试发射机编号只用于报告。

### LoRa 损失集中在原包和基底判断分歧的样本

| 比较条件 | WiSig | LoRa |
|---|---:|---:|
| 原包正确、基底错误，LCF1 纠回 | +1,146 | +77 |
| 原包错误、基底正确，LCF1 误伤 | −904 | −273 |
| 原包与基底均错，LCF1 纠回 | +2,049 | +219 |
| 原包与基底均对，LCF1 误伤 | −1,163 | −136 |

LoRa 在前两类合计少对 196 次，后两类多对 83 次，净少 113 次。15 台接收机中有 14 台净下降。保护基底已判对的样本值得单独训练，同时要监测保护过强造成的纠回减少。原始统计见[分歧与保留分析](../20261219-phase1-iq-local-fusion-wisig-lora-m128-r149/overview.md)和[发射机流向](../20261219-phase1-iq-local-fusion-wisig-lora-m128-r149/tx-flow.csv)。

### 波形相似度、参考一致与真实识别要分开验证

- **保留频谱条件。** 单独读出时域残差仍用到了由频谱编码生成的条件向量。直接删除整个频域分支会同时改变时域修正。最先可以删去的是未进入输出的频谱合成、局部融合、选择器和未用噪声传感器。
- **检查离散响应。** [R149 的另一组 LCF43 源包诊断](../20261219-phase1-iq-local-fusion-wisig-lora-m128-r149/response.html)中，一条 LoRa 记录的波形相对均方根差约为 0.000138%，参考响应差为 11.43%。这是一次近并列频谱峰切换的个案。剪枝后需要同时检查逐包决定、误伤和低城市表现。
- **区分教师与真值。** WiSig 上 LCF1 与干净 PAMF 一致的判定少了 506 次，实际多认对 1,128 次。用干净伪类指导训练时应保留原判断的保护和同预算波形对照。源侧代理收益与真实测试结果分别报告。
- **避免用更多候选掩盖选择困难。** [R155 的 CFL5](../20261220-phase1-iq-counter-filter-fix-wisig-lora-m320-r155/overview.md) 以 78.4836% 和 79.2861% 同时超过 PDV4，但两侧等权低于 LCF1。它是同口径的独立对照。两种方法分别适合观察收益的集中程度和双侧平衡。
- **让监督覆盖真正改变正误的事件。** [R159](../20261221-phase1-iq-event-direction-wisig-lora-m320-r159/overview.md) 的源域新噪声留出诊断中，每侧 7,200 条观测里只有 14 条和 79 条存在可翻转正误的动作。[R160](../20261221-phase1-iq-event-replay-wisig-lora-m320-r160/overview.md) 的事件重放对 WiSig 低城市提高了 0.07031 个百分点，LoRa 同一对照降低 0.00417 个百分点。需要匹配场景、包数和曝光预算。
- **换噪声复核。** [R161](../20261221-phase1-iq-path-contrast-fix-wisig-lora-m320-r161/overview.md) 的 9 种 LoRa 校准策略在原缓存代理净值上均为正，在 5 组新噪声上均值全部转负。同包双噪声适合训练一致性和发现反例，额外的独立噪声适合检查外推。这些后续实验提供方法依据，均未成为本轮父权重。

## 5. 压缩落点与可检验问题

| 结构 | 基底参数 | 末端参数 | 整网参数 | 相对原版减少 |
|---|---:|---:|---:|---:|
| R149 LCF1 完整研究模型 | 27,823,465 | 1,071,406 | 28,894,871 | — |
| LCP0 固定时域输出 | 27,186,425 | 583,452 | 27,769,877 | 3.89% |
| LCP1 至 LCP3 深剪结构 | 16,901,124 | 306,780 | 17,207,904 | 40.45% |

**第一步检验无效计算。** LCP0 保持同侧 PDV4 及其局部候选规则，裁去 637,040 个未参与基底推理的参数和 487,954 个未被时域输出使用的末端参数。将原本双列投影的第一列置零，保留第二列的计算布局。原权重文件和默认模型均保留。对照全七景预测差异，同时实测时延，避免把参数节省直接换算成加速。

**第二步检验主动剪枝。** LCP1 保留配对噪声基底，裁去外层 SRK1、PDV4 及候选计算链。对时域修正器中的稳定和瞬时两个隐藏层，按每个单元的输入与输出权重范数乘积保留一半。对比 LCP0 可测量这组主动改动的合计代价。两项共同改变，首轮无法单独归因到某一个被剪掉的模块。

**第三步检验能否补回损失。** LCP2 拟合同一源包上缓存的 PDV4 经原版时域修正后的波形。LCP3 在相同初始化、配对、样本顺序和预算上加入冻结 PAMF 的伪类判断间隔与保护损失。若配对的两个噪声下原版判断不稳定，或原版破坏深剪基底上与干净伪类一致的判断，则提高相应样本的训练权重。每侧更新 306,780 个参数，保留本侧原始识别器。LCP3 对 LCP2 测身份保护的增量，对 LCF1 测实际压缩后的净结果。

所有新行只用源端拟合，最后一步冻结。后续已在[独立源域诊断](../20261221-phase1-lcf1-source-ablation-wisig-lora-m2-r01/overview.md)中按基底和宽度分别干预，随后完成[仅缩窄隐藏层的 LCP4 测试](../20261221-phase1-lcf1-half-width-wisig-lora-m2-r01/overview.md)。新参数和训练选择取自源侧证据，保留本轮全部结果作为开发记录。

## 6. 如何加载原版和首轮四个压缩版本

实验目录和权重位于 N607。原版与压缩版分别使用对应的模型类和路径。数据集名为 `wisig` 或 `lora`，输入是本侧已有预处理约定下的 PyTorch 复数张量，形状为 `[批量, 采样点数]`，类型为 `complex64`。下面的片段在本轮发布目录中执行，示例只做一个选定版本的单包恢复。训练时的干净参考、噪声伙伴、评分真值和分类器都不在接口内。

```python
import torch
import bindings as b
from fit import load, policy
from lcf_prune import Original, Recovery
from lcf_prune_run import ROOT, old, validate_freeze


def open_recovery(side, key):
    policy()
    n = b.N[side]
    if key == "LCF1":
        folder = b.RUNS / old.RUN / side / key
        model = Original(key, n)
    else:
        folder = ROOT / side / key
        validate_freeze(side, key, b.read(folder / "frozen.json"))
        model = Recovery(key, n)
    return load(folder / "final.pt", model).eval().requires_grad_(False).cuda()


# y 是同侧的单包输入，已经位于 GPU。
with torch.no_grad():
    restored = open_recovery("wisig", "LCP3")(y)
```

原版在 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-local-fusion-wisig-lora-m128-r149/<side>/LCF1/final.pt`。压缩版在 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261221-phase1-lcf1-pruning-wisig-lora-m8-r01/<side>/<key>/final.pt`。结构构造时会先创建原版模块，再保留需要的子模块。严格加载各自的末步权重后，实际前向仅运行当前版本。单包计时不含模型构造、权重加载和磁盘读取。
