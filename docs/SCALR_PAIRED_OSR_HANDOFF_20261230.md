# SCALR 双路注册与 OSR 单包交接

本页约定输入、状态加载、追加注册及逐名验证。实验是否已完成以各自报告和已生成的状态为准。实现见[双路接口](../experiments/pamf_phase2_practical/scalr_paired_handoff.py)，回放检查见[单包测试](../tests/test_scalr_paired_handoff.py)。

## 观测与状态

WiSig 使用已补偿公共时延的 256 点固定观测，25 MHz 模拟窗口为 [24,280)。每条记录只接收一次，进入接口前已对齐。原始 PAMF 输入原观测，第二份 PAMF 输入同包的 PGT2-E 输出。两路的物理相位、时域、子带分支始终使用同一原观测。两份 PAMF 均为冻结的三视图识别器，使用相同的源端坐标映射。每个接收机只用自己的注册支持。闭集关闭拒识，OSR 在提名完成后单独核验。

N607 的运行目录以 `runs/<run_id>/<scope>/aligned/<rx>` 为准。开发闭集为 `closed/aligned/1-1` 与 `closed/aligned/14-7`，OSR 对照为 `open/aligned/1-20`。表中各行按顺序叠加。同一前缀下，旧类 6 个，已注册新类数 n 取 0、5、10、20。每类有 5 条不同的物理支持。

| 状态 | 加载参数 | 内容 |
|---|---|---|
| R97 | `dual_dir` | 两路 R88 及相同接收 IQ 的物理状态 |
| R99 | `metric_dir` | 共享相位和类内散布度量 |
| R100 | `steering_dir` | 频偏修正与每类角度混合 |
| R101 | `continuity_dir` | 独立恢复特征度量和相邻批次竞争 |
| R102 | `trust_dir` | 每个接收机按支持留一预测校准的双路权重 |
| R103 | `stack_dir` | 早期两路分数对最终提名的交叉拟合校准 |
| R104 | `memory_dir` | 临近批次竞争时复核前一注册前缀 |
| R106 | `witness_dir` | 从 R104 直接加载，按原始子带和同一条支持的 PAMF 证据重排全部新类 |
| R107 | `guarded_dir` | 从 R104 直接加载，保护历史新增类免受重排引起的本批挤出 |
| R109 | `background_dir` | 从 R104 直接加载，通过其他在册设备的支持估计每条支持的匹配背景，再重建 R107 主方法及背景校正 |
| R112 | `spectral_dir` | 从 R104 直接加载，用本接收机支持重建局部复数白化、频带权重与标准化匹配 |
| R114 | `prefix_dir` | 从 R104 直接加载，在 R112 上对证据相冲的当前包重新执行必要的历史判断 |
| R117 | `originals_dir` | 从 R104 直接加载，重建 R114 和原六类内部校正 |

## 预测与更新

在原发布的环境中构造模型。以下是 R109 的例子，`runs` 为 N607 项目的运行目录，`config` 是 R109 的已解析配置。其余版本可按上表增减状态目录。

```python
from experiments.pamf_phase2_practical import scalr_paired_handoff as api

u = next(v for v in config["units"] if v["scope"] == "open" and v["rx"] == "1-20")
n = 20
sid = u["splits"][config["sessions"].index(n)]

def leaf(key):
    return runs / config[key] / u["scope"] / "aligned" / u["rx"]

state = api.load(leaf("reference"), leaf("cached"), n=n, split_id=sid,
                 steering_dir=leaf("prior"), continuity_dir=leaf("source_pair"),
                 trust_dir=leaf("prior_weight"), stack_dir=leaf("calibration"),
                 memory_dir=leaf("memory_source"), background_dir=leaf("run_id"))
item = api.observed_candidates(state, iq, reader=reader, bridge=bridge, net=net,
                               source_classes=source_classes)
```

复现 R106 或 R107 时使用该轮配置，最后一项分别改成 `witness_dir` 或 `guarded_dir`。复现 R112 时用该轮配置并改成 `spectral_dir`。R114 改成 `prefix_dir`，R117 改成 `originals_dir`。每次只选一种匹配策略。R104 和更早版本按相应前缀结束，例如 R101 将 `continuity_dir` 指向自身的运行目录。

`iq` 是 (2,256) 的 float32 数组。`reader`、`bridge`、`net` 和源类表必须与对应发布的无查询检查一致。若已有同包映射，直接调用 `api.candidates(state, raw, restored)`。两路都保留同一份 `observed_iq`。支持和查询不得交换，查询统计不参与拟合。接口只接收单包。相同分数按设备名升序打破平局。

注册追加调用 `state.append(new_classes, raw_support, restored_support, y, ids, new_split_id)`，返回新状态，保留原状态。只追加本批记录。y 按扩充后的完整类表索引，逐类连续排列。新状态重算共享度量、中心及适用的校准。下游按新前缀刷新对应验证状态，保持与提名使用的类表一致。

| 字段 | 解释 |
|---|---|
| `classes`、`coordinate_version` | 类别列顺序和前缀坐标，随新增注册变化 |
| `candidate_order`、`winner` | 从高到低的列号及闭集首选 |
| `scores`、`raw_scores`、`restored_scores` | 最终分数与两路各自的早期 R88 分数，未经跨包归一化 |
| `local_distances` | 共享残差度量下的弦距离，越小越近，和分类分数方向相反 |
| `margin`、`group_gap`、`arrival_gap` | 前两名差，原六类最高分减全部新增最高分，以及此前注册组最高分减本批最高分 |
| `entropy`、`agree` | 当前分数经 softmax 后的熵，以及两路早期首选是否相同。熵仅用于相对诊断 |
| `paired_weight`、`early_weights` | R102 及后续版本的双路权重，R103 的两个共享校准系数 |
| `subband_peak`、`paired_match`、`direct_match` | R106 起的原始子带相似度、同条支持的联合乘积分数及直通对照 |
| `subband_z`、`paired_z`、`direct_z` | R109 原始子带、同条支持联合匹配、直通匹配的逐类标准化峰值。每条支持先用其他设备的各自最佳匹配估计均值和标准差，再对本包的分数标准化，最后在类内取最大值 |

R109 的标准化分数描述当前记录相对于在册其他身份的匹配强度。单包接口返回三组逐类分数，便于独立检查物理和神经证据是否一致。每次追加注册均按当前支持重新计算背景，历史状态保持。R182 对照只读取指定名称的冻结核验值，分类与背景估计均不读拒识结果。

R112 另提供 `whitened_peak`、`whitened_z` 和 `background_scores`，依次为各类白化后的最强匹配、按异类参照标准化后的最强匹配以及同一物理包的 R109 分数。白化只使用当前接收机已经注册的物理记录。R112 状态文件保存重建所需的名单和版本信息，加载时还需要 R104 的全部祖先状态。R111 的换名接口只使用 R109 的状态。

R114 提供 `spectral_scores`、`initial_vote` 和 `prior_vote`，分别为同包 R112 分数、原六类前缀与上一期前缀的复核身份列号。复核值为 −1 表示该包未触发此项。每次重新使用已保存的历史登记状态处理当前包。原始与恢复 PAMF 用同一物理记录，历史提名来自当前包在较短名单上的计算。

R117 的 `prefix_scores` 与 `prefix_direct` 分别提供同包的 R114 双路、直通分数。原六类内部校正同时适用于 6 类初始阶段和后续注册。若只要原 R116 的共识交接，请按上节单独加载 R114 状态。

## 固定拒识器

`verifier_scores` 是同一包、同一前缀、相同列顺序下，R182 PAGR 的 `locked_clipped` 逐名分数。调用方按物理包 ID 绑定，分数 ≥ 0 通过。实验回放在[验证绑定入口](../experiments/pamf_phase2_practical/scalr_transfer_run.py)检查 split、物理 ID 和类表。

```python
native = api.verified_nomination(item, verifier_scores, classes=verifier_classes, split_id=sid)
fixed = api.verified_nomination(item, verifier_scores, classes=verifier_classes, split_id=sid,
                                 retain_membership=True)
joint = api.verified_nomination(item, verifier_scores, classes=verifier_classes, split_id=sid,
                                 both_required=True)
```

- 默认方式由闭集首选的核验结果决定接收或拒绝，适用于测量真实提名变化对误收的影响。
- 保留成员判定时，原始 R88 的首选通过才允许接收。若新旧名称都通过，输出新的闭集首选。若仅原名称通过，保留它。此时接收的物理包集合逐条不变，成员分数和 AUROC 也保持原值。正确接收的变化只来自已接收包内的换名。
- 双名核验时取 R88 首选和当前首选的较小验证分数。两项都通过才接收，身份采用当前首选。两者同名时只需验证该名称一次。此方式和保留成员判定互斥。
- 被拒时 `identity` 为 `None`。`membership_score` 是成员判定分数，`identity_score` 是实际提名对应的分数。两者在保留成员判定的模式中可能不同。改变门限时应重新执行提名交接，固定门限下的换名结果仅描述该工作点。

## 两个提名之间选择身份

R111 的单包接口基于 R109 状态，同时使用同包的 R107 与 R109 候选。使用包含下列接口的发布版本加载 R109 原状态即可，无需重做注册。现有验证器为当前在册名称提供同一观测的分数，调用方检查物理记录与列顺序，阈值保持为 0。

```python
from experiments.pamf_phase2_practical.scalr_verified_choice import handoff

joint = handoff(item, verifier_scores, classes=verifier_classes, split_id=sid)
```

`item` 来自上面的单包接口。`guarded_scores` 是同包 R107 得分，`scores` 是 R109 得分。R107 提名的验证分数决定是否接收。只有 R109 提名的验证分数严格更高，且其名称也是原始子带或联合校准的首选，才用 R109 的提名。两者同名或验证同分沿用 R107。返回的 `membership_score` 逐包等于 R107 验证分数，`identity_score` 始终大于或等于它。任何共同门限下，接收集合和未知误收都与 R107 一致。拒绝时 `identity` 是 `None`，`candidate` 仅作分析。

参数 `mode="both"` 要求两种校准证据都同意 R109，`mode="score"` 只比较验证分数，默认 `mode="either"` 要求至少一种校准证据同意。这里的两种证据是子带与联合匹配。前一节 `both_required=True` 则要求两个候选名称都被接收，直接改变成员判断。各项对照分开报告。

## R116 的同包双路一致性

使用 R114 的 `prefix_dir` 载入，获得该物理包的 `item`。R114 的 `direct` 是同算法直通分数，`scores` 是恢复支路参与后的完整分数，`guarded_scores` 是共享上游的 R107 分数。原始 R88 分数使用 `raw`。四种交接都在同一冻结验证器的同名分数上计算。

```python
from experiments.pamf_phase2_practical.scalr_verified_choice import route_handoff

result = route_handoff(item, verifier_scores, classes=verifier_classes,
                       split_id=sid, policy="route_agreement")
```

两份 R114 提名若相同，采用该名称，否则采用 R107 首选。由此得到共识提名。下表列出各工作方式的操作。所有比较均只针对这一条物理包。

| 参数 | 核验办法 |
|---|---|
| `route_agreement` | 只核验共识提名 |
| `route_strict` | 同时核验共识提名和 R88 原提名，取较小分数 |
| `route_selective` | 两份 R114 不同名才额外要求 R88 通过 |
| `route_held` | 始终用 R107 的分数作成员判断，仅在共识提名核验分更高时才换名 |

调用方提供的 `verifier_scores` 必须指向同一包和当前登记前缀。`agree` 表示 R114 两路是否同名。拒绝时 `identity` 为空，`candidate` 仍供计算已知闭集准确率。该函数不更新验证器或登记状态。

## R119 保持接收集合的受限换名

加载带有 `originals_dir` 的 R117。返回的单包结果同时含有 R88、R107、R114 和 R117 的候选，历史方法均在当前包上计算。使用同一接收机和当前登记前缀的已冻结逐名核验分。

```python
from experiments.pamf_phase2_practical.scalr_verified_choice import roster_handoff

result = roster_handoff(item, verifier_scores, classes=verifier_classes,
                        split_id=sid, policy="roster_selective")
```

`member_policy` 给出成员判定方式，`membership_score` 逐包等于该方式的原分。门限为 0 时，只有此分数不小于 0 才接受。该包的 `candidate` 从下面规定的候选中取核验分最高者。平分先保留原提名，再按表述顺序处理。输出的 `identity_score` 不低于原提名的核验分。拒绝时 `identity` 为 `None`，`switched` 仅标识已接收且换名的包。

| 参数 | 沿用的成员判定 | 除原提名外可复核的名称 |
|---|---|---|
| `roster_selective` | R116 分歧时加验 R88 | R117 双路、直通和 R114 双路、直通 |
| `roster_strict` | R116 始终加验 R88 | 同上 |
| `roster_agreement` | R116 共识提名 | 同上 |
| `roster_prefix` | R116 分歧时加验 R88 | R114 双路与直通 |
| `roster_latest` | R116 分歧时加验 R88 | R117 双路与直通 |
| `roster_inside` | R116 分歧时加验 R88 | 原提名和 R117 双路均属最初六类时复核后者 |
| `roster_raw` | R88 | R117 双路、直通和 R114 双路、直通 |
| `roster_raw_direct` | R88 | R117、R114 的直通提名 |
| `roster_raw_paired` | R88 | R117、R114 的双路提名 |

R116 共识首选在两条 R114 同名时用 R114，存在分歧时用同一物理包的 R107 提名。核验分只在当前包的候选中比较。每套验证器单独计算，保持该验证器的原门限。分类及拒识均不更新参数。

## R122 双名通过后换名

沿用 R117 的单包加载方式和 R119 的同名核验表。与 R119 比较分数大小的规则分开。只检查原提名和建议提名是否分别通过各自的零门限。

```python
from experiments.pamf_phase2_practical.scalr_verified_choice import confirmed_handoff

result = confirmed_handoff(item, verifier_scores, classes=verifier_classes,
                           split_id=sid, policy="hold_consensus")
```

- `hold_consensus` 保留 R88 的接收决定。若也通过 R116 共识提名的验证，就使用该名称，否则保留 R88。R116 共识为 R114 两路同名时取该名称，有分歧时采用 R107。
- `hold_latest` 改为检验 R117 双路与直通的共识，分歧时同样采用 R107。`hold_paired` 和 `hold_direct` 分别直接提议 R117 双路或 R117 直通的首选。三者均沿用 R88 成员分数。
- `hold_selective` 沿用 R116 分歧时加验 R88 的成员判定，允许换为核验通过的 R117 共识名称。

每个方案固定原接收集合。只在两个名称都通过时换名。被拒包返回 `identity=None`。该接口的 `identity_score` 可以低于 `membership_score`，接收时两者都通过。多门限分析必须在每个门限重新决定换名。若门限为 h，原分和建议分分别为 s、t，接收条件为 s≥h，换名条件为 min(s,t)≥h。整条 OSCR 曲线由 s 处的原正确量和 min(s,t) 处的正确量差合并得到，分数相同的事件一起处理。

## R123 从单条接收 IQ 到身份或拒绝

此入口使用已注册的 RX1-20 四期快照、对应的 PGT2-E 和 R220 发布接口。只需同一条已补偿时延的接收记录，保留原 IQ 物理分支。原始、恢复两路各调用一次 PAMF 的相位集合提取。分类两路采用 R97 的原映射，恢复侧拒识特征另按 R220 的规则映射。原始 C8 方向在转换比较张量精度前取出。

在 R123 的 N607 发布目录使用 CVS-RFFI。将已冻结 R220 发布目录和其下的 `code` 加入该进程的 `PYTHONPATH`。完整路径和命令在本轮运行报告中。使用包中的 `configs/pamf_phase2_scalr_live_handoff_20261230.json`。

```python
from experiments.pamf_phase2_practical.scalr_shared_run import context
from experiments.pamf_phase2_practical.scalr_single_packet import Frontend, Snapshot

cfg, rt, root = context("configs/pamf_phase2_scalr_live_handoff_20261230.json")
frontend = Frontend.load(cfg, rt)
state = Snapshot.load(frontend, cfg, root.parent, 20)
decision = state.predict_one(received, method="hold_consensus", gate="R220")
identity = decision["identity"]
```

`received` 是形状 (2, 256) 的 float32 数组。最后一个加载参数是累计新增类别数，取 0、5、10、20。新一批注册完成后更换快照。前端仅加载一次，不跨包缓存观测。加载时检查分类侧和拒识侧类表及支持 ID。提名和判定只看当期状态。

- 默认 `hold_consensus` 保持 R88 的成员分数，并采用 R122 的双名通过规则。可选 `route_selective`、`route_strict`、`route_agreement`，也可直接使用 `raw`、`originals` 或 `orig_direct` 的名称。
- `gate="R220"` 使用 R215 同期保护项的共用读出实现。选择 `"R182"` 使用同一套基础状态的 `locked_clipped`。每包同时计算两个工作点，调用方显式选择其一。结果中的 `margin` 为所选规则的成员分，达到 0 则接收。`raw` 和 `closed` 始终分别保留 R88 原始首选与 R117 双路闭集首选。
- 已有 R114 或 R117 分类状态可以单独调用 `api.prepare(state)`，再调用原来的 `api.candidates` 或 `api.observed_candidates`。快速读出合并同包物理计算、保存当前包在登记前缀上的中间分数、跳过实验消融。追加支持后，对更新后的状态重新调用 `prepare`。

部署只读取上游登记和模型文件。独立验证驱动程序另在预测冻结之后比较历史批处理结果，对比表不参与 `Snapshot.predict_one`。

## R124 注册时预计算

在 R124 对应发布目录使用 `configs/pamf_phase2_scalr_cached_handoff_20261230.json`。原来的 R123 用法保持有效。要启用固定支持投影，按上面的 R123 方法装载同一套模型和核验器，再在装载阶段加上 `cached=True`。

```python
cfg, rt, root = context("configs/pamf_phase2_scalr_cached_handoff_20261230.json")
frontend = Frontend.load(cfg, rt)
state = Snapshot.load(frontend, cfg, root.parent, 20, cached=True)
decision = state.predict_one(received, method="hold_consensus", gate="R220")
```

已有登记好的 R114 或 R117 分类器时，使用 `fast = api.prepare(model, cached=True)`。每次调用 `api.candidates(fast, raw, restored)` 只输入同一包的两种描述。该对象预计算子带、留一折和分类头核系数。仅在当前包内共用核向量、补偿角和历史前缀分数。改变接收机、登记名单、支持或坐标后，为新状态重新调用 prepare。当前投影数组的字节数可从 `fast.projections.nbytes` 读取。默认关闭缓存时仍使用 R123 计算路径。

## R128 同包合并前向

已配对验证的单包快速用法是 R128 前端、R124 缓存投影、R117 分类和 R220 核验。执行目录和模块搜索路径见 [R128 记录](../automation_reports/CV-SincNet/20261230-phase2-scalr-phase-batch-wisig-s2026092701-r128/report.md)。在该发布目录加载配置，沿用 R220 的两个 Python 模块目录。

```python
from experiments.pamf_phase2_practical.scalr_shared_run import context
from experiments.pamf_phase2_practical.scalr_packed_pair import PhaseFrontend
from experiments.pamf_phase2_practical.scalr_single_packet import Snapshot

cfg, rt, root = context("configs/pamf_phase2_scalr_phase_batch_20261230.json")
front = PhaseFrontend.load(cfg, rt)
snap = Snapshot.load(front, cfg, root.parent, 20, cached=True)
decision = snap.predict_one(received, method="hold_consensus", gate="R220")
identity = decision["identity"]
```

`received` 仍为同一条已经补偿的 float32 IQ，形状为 (2, 256)。只调用一次 PGT2-E，原始和恢复各 8 个相位打包进一次 PAMF 前向。分类和核验采用各自的冻结映射。这里的 16 个视图只来自当前包，下一包重新计算。当前实现用前向钩子获取时域和功放响应，读出期间由同一调用者独占 reader。

接口返回的 `accepted` 表示是否接收，`candidate` 是候选名称，拒识时 `identity` 为 None。严格双名通过可用 `method="route_strict"`。加载参数 20 依然是累计新增数，早期使用 0、5、10 对应状态。每次变更登记名单，重新创建当前快照。不要将五阶段预算实验的状态直接交给四阶段核验器。

在 RX1-20 的 [同包实测](../automation_reports/CV-SincNet/20261230-phase2-scalr-phase-batch-wisig-s2026092701-r128/comparison.html) 中，1,728 条、四期、两个核验器和七种交接的接受与身份决定和 R124 保持一致。同名核验分存在最大 5.57×10⁻⁶ 的浮点差别。26 类时整条链路的配对 P50 从 580.83 ms 降到 295.25 ms。绝对速度会随并发负载和硬件变化。

## R120 多预算闭集注册

在本轮预算发布目录中使用 `SharedBudget`。K1、K5、K10、K20 的支持互不混用。每个阶段只传新登记的类别、标签和物理记录，按 6→8→11→16→26 变化。初始 `previous=None`，后续 `labels` 在累计类表上从前期类数开始编号。同一物理包的两路都携带原始 `observed_iq`。

```python
from experiments.pamf_phase2_practical.milkr.scalr_shared_budget import SharedBudget

state = SharedBudget.extend(previous, k, new_names, (a, b), labels, ids, rule, split_id)
state.save_delta(folder / f"support-{n}.npz", a, b)
restored = SharedBudget.load(folder, n, split_ids)
out = restored.predict_one(raw_query, paired_query)
```

`n` 表示累计新增数，取 0、2、5、10、20。`split_ids` 为该预算同接收机的有序划分。单记录只返回闭集候选，不绑定 K5 四阶段的拒识状态。R120 在 8 类登记后再注册到 11 类，旧的 6→11 快照使用各自版本。

## R132 多预算单包加速

每次追加登记后，在当前接收机上准备一次投影。K5、K10、K20 各自使用自己的五阶段登记状态，K1 走原有单样本入口。实测结果见 [R132](../automation_reports/CV-SincNet/20261230-phase2-scalr-ready-budget-wisig-s2026092701-r132/comparison.html)。

```python
from experiments.pamf_phase2_practical.milkr.scalr_shared_budget import SharedBudget, PreparedBudget

state = SharedBudget.load(folder, n, split_ids)
fast = PreparedBudget.prepare(state)
out = fast.predict_one(raw_query, paired_query)
```

这里的两个输入为同一条观测的原始、恢复侧映射特征字典，都保留同一份未恢复的 `observed_iq`。每次调用返回完整类别得分、同法直通分数、原始与恢复 R88 分数、候选排序、分差和坐标版本。缓存不含查询状态。五阶段的快照和四阶段 OSR 验证库各自独立。

## R133 和 R134 只登记新设备

随机种子和接收机基础与 R117 开发组一致，旧类没有任何目标支持。注册后按累计新增数 `n=5,10,20` 加载本期文件。其中 `sid` 是该期的 C0 登记编号。原六类阶段只使用冻结的分类头，此时没有新增登记快照。

```python
from experiments.pamf_phase2_practical.milkr.scalr_class_holdout import HeldOut

state = HeldOut.load(folder / f"arrival-{n}.npz", sid)
out = state.predict_one(raw_query, paired_query)
assert out["old_support"] == 0
```

R133 在自己的目录用 `scalr_arrival_only.ArrivalOnly.load`。R134 用同一接收机的新增支持重建整设备留出校准量，输出仍为闭集候选。原有 R182 与 R220 的六类支持库含 30 条旧设备观测，直接接入会改变此实验的观测条件。读出见 [R134 成绩](../automation_reports/CV-SincNet/20261230-phase2-scalr-class-holdout-wisig-s2026092701-r134/comparison.html)。

## R136 固定旧库后追加新类

用 `Arrivals` 保存可部署子集。初始六台各 5 条，以后本次到达的每台新设备 10 条。旧库 30 条在后续各期复用。外层对照的额外旧设备记录不保存到此状态。每期目录保留按 `n=0,2,5,10,20` 命名的增量，重载需要同一接收机从初期到本期的文件。

```python
from experiments.pamf_phase2_practical.milkr.scalr_arrival_budget import Arrivals

state = Arrivals.extend(previous, new_names, (a, b), labels, ids, rule, sid)
state.save_delta(folder / f"arrival-{n}.npz", a, b)
restored = Arrivals.load(folder, n, split_ids)
out = restored.predict_one(raw_query, paired_query)
```

`labels` 按累计名单顺序连续编号，初期为 0 至 5，每个重复 5 次。首次追加为 6 和 7，每个重复 10 次。两路使用同一物理 ID、列序与原始 IQ，`previous` 初期为 `None`。完整对照用的 `Panel` 接收 K10 外层观测，只用于研究。实际部署调用 `Arrivals`，不需要额外的旧样本。

## R138 逐名核验的额外对照

沿用 R117 的单包分数与同一观测的验证器分数，使用 [双路优于原名才提议换名的接口](../experiments/pamf_phase2_practical/scalr_robust_handoff.py)。

```python
from experiments.pamf_phase2_practical.scalr_robust_handoff import handoff

result = handoff(item, verifier_scores, classes=verifier_classes,
                 split_id=sid, policy="hold_dominant")
```

`hold_dominant` 先比较 R117 双路和直通对原 R88 提名的最低改进，再要求原名和建议名都获验证。原名未通过时拒绝，原名通过、建议名未通过时仍用原名。严格对照 `strict_dominant` 会拒绝后一种情况。其余属性与 R122 的命名一致。[30 个接口的同包比较](../automation_reports/CV-SincNet/20261230-phase2-scalr-robust-handoff-wisig-s2026092701-r138/comparison.html)中，主方案在 R220 上比 R122 少接对 2 条，部署推荐继续使用 `hold_consensus`。

## R139 同一个单包接口读出 R220 和 R243

当前已验证的组合为 4 期、每台 5 条、RX1-20。使用 [R139 运行记录](../automation_reports/CV-SincNet/20261230-phase2-scalr-delayed-live-wisig-s2026092701-r139/report.md) 中的执行目录、CVS-RFFI 环境和 R243 两个模块路径。核验器的冻结实现与状态分别从 R243 发布目录和相应运行目录加载。R220 的登记与主余量继续保留。

```python
from experiments.pamf_phase2_practical.scalr_shared_run import context
from experiments.pamf_phase2_practical.scalr_packed_pair import PhaseFrontend
from experiments.pamf_phase2_practical.scalr_delayed_handoff import DelayedSnapshot

cfg, rt, root = context("configs/pamf_phase2_scalr_delayed_live_20261230.json")
front = PhaseFrontend.load(cfg, rt)
snap = DelayedSnapshot.load(front, cfg, root.parent, 20)
result = snap.predict_one(received, method="hold_consensus", gate="R243")
identity = result["identity"]
```

`received` 为一条对齐后的 float32 接收波形，形状 (2, 256)。参数 20 是累计新增数，整组取 0、5、10、20。`hold_consensus` 仅在原名和建议名都获核验时换名，保留原有接收集合。`route_strict` 要求两名都通过。`gate` 可取 `R220` 或 `R243`。实际接收以 `accepted` 为准。被拒时 `identity` 为 None，`candidate` 仅供诊断。`membership_score` 决定是否接收，`identity_score` 对应提名的核验值。

[实现](../experiments/pamf_phase2_practical/scalr_delayed_handoff.py) 复用一条包的各期原始分类分数。在接收机、登记物理 ID、类表、划分及坐标匹配后才读出对应核验状态。R243 的到达统计依赖已登记新类。更新支持后，分类和核验都换为新状态。这里的四期状态与后续五期预算研究彼此独立。

## R140 无旧支持的响应参照

使用 R140 自己的 `arrival-<n>.npz`，其中只含新增设备的合法登记信息。原六类的冷启动采用冻结头。累计新增数取 5、10、20。

```python
from experiments.pamf_phase2_practical.milkr.scalr_response_rank import ResponseRank

state = ResponseRank.load(folder / f"arrival-{n}.npz", sid)
out = state.predict_one(raw_query, paired_query)
assert out["old_support"] == 0
```

这个接口用于研究新设备支持对旧头的作用。[两机验证](../automation_reports/CV-SincNet/20261230-phase2-scalr-response-rank-wisig-s2026092701-r140/comparison.html)中，新增召回提高而旧类下降，未通过扩验条件。

## 在相同的旧 5 新 10 登记库上研究两类改动

R142 的 [Joint](../experiments/pamf_phase2_practical/milkr/scalr_joint_residual.py) 用登记设备的类内变化更新核度量，并用全部新登记记录计算类别中心。R144 的 [Balanced](../experiments/pamf_phase2_practical/milkr/scalr_balanced_slots.py) 让每对同类新录波至少在一组中共同注册，末级再计算均匀抽 5 条后最高分的期望。两项实验沿用 R136 的旧类 30 条和新增每类 10 条。各自用本次运行与本接收机的有序快照，按需导入其中一个方法。

```python
from experiments.pamf_phase2_practical.milkr.scalr_joint_residual import Joint
from experiments.pamf_phase2_practical.milkr.scalr_balanced_slots import Balanced

state = Balanced.load(folder, n, split_ids)
out = state.predict_one(raw_query, paired_query)
assert not out["rejection_enabled"]
```

`n` 为累计新增数，取 0、2、5、10、20。要用 R142，把加载类换成 `Joint`，并使用 R142 对应目录。也可以按前文 R136 的示例用各自的 `extend` 和 `save_delta` 更新状态。两种方法在预测前重建支持投影，输出的 `coordinate_version` 分开标识。两路特征必须来自同一条接收记录，物理分支始终保留原始 IQ。

## R146 固定组别的新增重排

```python
from experiments.pamf_phase2_practical.milkr.scalr_anchored_rank import Anchored

state = Anchored.load(folder, n, split_ids)
out = state.predict_one(raw_query, paired_query)
old_and_group = out["anchor_scores"]
rank_source = out["evidence_scores"]
```

两套分数从本次登记和当前包共同计算。输出的 `scores` 前 6 个值逐项保留 `anchor_scores`，新增部分为同一组分数在 `evidence_scores` 提供的顺序下的重排。最高分并列时保留原始判定。开集接收前仍须核验新提名的实际身份。五期的 O5N10 并未调用四期 K5 的 R243 状态。

## R148 等预算重排

每台旧设备和新设备均提供 K 条，K 取 10 或 20。每档、每台接收机的五期支持增量分别保存在对应的 K 目录下。使用 [R148](../automation_reports/CV-SincNet/20261230-phase2-scalr-protected-budget-wisig-s2026092701-r148/report.md) 本次登记作为输入，调用[保护性预算接口](../experiments/pamf_phase2_practical/milkr/scalr_protected_budget.py)。

```python
from experiments.pamf_phase2_practical.milkr.scalr_protected_budget import ProtectedBudget

fast = ProtectedBudget.load(folder, n, split_ids)
out = fast.predict_one(raw_query, paired_query)
```

已持有当前 `SharedBudget` 时，可使用 `ProtectedBudget.prepare(state)`。每次登记变化后重新准备新状态。返回原有提名、类别分数、排序、直通对照、原始和恢复 R88、组间分差等字段，另用 `anchor_scores` 与 `evidence_scores` 提供对应 R120 参照和重排前的共享度量。K10 和 K20 在开发两机有小幅增益，均未达到扩大复验条件。实际选型见[联合报告](SCALR_PAGR_OSR_20261230.md)。
