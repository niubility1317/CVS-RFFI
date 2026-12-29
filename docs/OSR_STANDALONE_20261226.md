# 独立拒识模块与 R88 开集联测

[R243 精简状态](#osr-compact-revision) · [R237 单包加速](#osr-r237) · [R230 同包联测入口](#osr-r230) · [独立拒识接口与登记状态](#osr-r220) · [同名约束及 95% 上限](osr_flow/temporal.html)

**恢复器可替换。** 见 [通用判定接口](#osr-portable) 和 [同一算法的两种前端对照](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r161/report.md)。更换特征前端时按版本重新建立登记状态。

**当前恢复器为 PAGR-Net PGT2-E。** 见 [R160 加载与增量接口](#r160pagr-net-pgt2-e-独立拒识入口)和[当前配对诊断](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r160/report.md)。旧版 DURA 配置保留历史身份。

[开集拒识流程图和交互演示](osr_flow/index.html) · [矢量流程图](osr_flow/flow.svg)

**域适应与增量注册从本次起使用 SCALR R88，拒识器单独注册和判断。** [R88 联测](../automation_reports/CV-SincNet/20261227-phase2-osr-clean-r88-wisig-s2026092701-r01/report.md)与[交互结果](../automation_reports/CV-SincNet/20261227-phase2-osr-clean-r88-wisig-s2026092701-r01/compare.html)采用相同的 5-shot 6→11→16→26 序列。仅用 WiSig。日常联测全部使用 practical 观测，用户指定的全 clean 是单独的配对诊断。

[注册与提名入口](../experiments/osr/clean_r88.py)直接从 R88 原发布目录加载 neighbor（提交 7b9fa159），按 S0Q0 用未经恢复的支持与查询。在已冻结的 PAMF、C8 下先调用 Registration.start，以后只给 append 本批支持。独立拒识使用接收与 DURA 双路，加载 [R67 模块](../experiments/osr/cohort_offset.py) 的 Membership，逐条调用 `verify_one(feature, space=SPACE, arm="exact_offset")` 后再用 `attach` 接入身份。两侧单独建库，不需要上传地面逐条源特征或地面原始 IQ。

## 候选名称验证与无提名验证

[OSR r89 实现](../experiments/osr/named_support.py) 从同一份注册状态提供两种入口。沿用 OSR r76 特征空间，支持样本仍由未恢复和 DURA 两路独立编码。新增接口只依赖已注册的设备名称，任意分类器均可提供名称。提名顺序变化时按名称找到相应设备。新名字需先完成合法增量注册。更换特征空间仍要独立重建状态。

|调用|输出与适用场合|
|---|---|
|`verify_one(feature, space=SPACE)`|无提名的成员判定，固定为 r76 的 partial_linked，可以继续用 attach 展示身份。|
|`verify_all(feature, space=SPACE)`|每台已注册设备两项候选分数，行顺序为 model.names，列顺序为 model.claim_arms。|
|`verify_claim(feature, name, space=SPACE)`|选择设备名对应的验证结果，返回原提名或拒绝。默认 named_plus。未知名称报错。|

```python
from pathlib import Path
from experiments.osr.named_support import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r89")
model = Membership.load(folder / "osr/state-26.npz")
feature = model.gate.x[0, 0]
name = model.names[0]
independent = model.verify_one(feature, space=SPACE)
options = model.verify_all(feature, space=SPACE)
selected = model.verify_claim(feature, name, space=SPACE)
print(independent["arm"], options.shape, selected["arm"], selected["output"])
```

示例用一条登记记录核对各入口，正式推理只需调用所选入口一次。若已计算 options，可直接按注册名与验证列取值，分数 ≥0 即接收。单独验证结果与候选验证结果可能不同。后者以 R88 给出的设备名选择相应分数，原始提名始终不改写。详见[四阶段实验与成本](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r89/report.md)。

[OSR r90](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r90/report.md) 的 `experiments.osr.named_tail` 使用相同入口和专有状态，`verify_all` 返回每台三列分数。第一列与 r89 的主版一致，第二列放开负向修正，第三列为默认的双侧线性修正。两种新列均保留 `verify_one` 原 R76 判定。

### 六路验证状态

R94 和 R95 延用 R76 双核输入，各自加载 `named_overlap`、`named_scatter` 的状态。R96 的 [named_views](../experiments/osr/named_views.py) 采用 R87 六路特征空间，因此注册和推理都使用本模块的 `encode`、`extract` 和 `SPACE`。从同一份 practical 观测生成接收与 DURA 双路。每个前缀可单独重载，特征空间变更时需用合法支持重建。三版的无提名入口仍给出 R76 判定。

```python
from pathlib import Path
from experiments.osr.named_views import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r96/osr")
model = Membership.load(root / "state-26.npz")
feature = model.gate.x[-1, 0]  # 只用已注册样本做接口检查
options = model.verify_all(feature, space=SPACE)
decision = model.verify_claim(feature, model.names[-1], space=SPACE)
assert decision["margin"] == options[-1, model.claim_arms.index("joint_pair")]
```

实际单包验证时用当前记录的特征与 R88 的设备名。R96 的三列依次为 `proxy_pair`、`six_pair`、`joint_pair`，默认使用最后一列。若已生成完整分数表，可直接按 `model.names.index(name)` 和列名取分，避免重复计算。[交互报告](OSR_R88_DEVELOPMENT.html#flow)中 R89 至 R96 的“新设备注册前后”用于评分后诊断，部署仅需当前状态和单包。

### 注册变化与直接验证

R97、R98、R99 和 R100 继续使用同一个六路输入空间，各自独立加载对应版本的注册状态。R97、R98 和 R100 在单个状态里保留当前注册库及上次扩库的设备数量。已登记设备在当前库与上一前缀中按同名比较。新设备以上一前缀的最强模板为参考。每次只输入当前的一条记录，旧查询无需保存或重新上传。

R100 的 [named_direct](../experiments/osr/named_direct.py) 主版与 direct_only 对照使用六路判别的独立入口。完整表还包括 R96 供配对研究。两列单包验证都跳过 R67 评分，注册时仍保存兼容无提名入口和 R96 对照的参数。该版本在末轮损失较多正确身份，保留为机制消融。

```python
from pathlib import Path
from experiments.osr.named_direct import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r100/osr")
model = Membership.load(root / "state-26.npz")
feature = model.gate.x[-1, 0]  # 使用已登记特征检查接口
name = model.names[-1]
decision = model.verify_claim(feature, name, space=SPACE, arm="direct_change")
```

实际部署候选名由外部分类器提供。主版 `direct_change` 计算当期分数和新增证据，`direct_only` 仅用当期分数。无提名时沿用 `verify_one` 独立成员判断。三者的工作点和性能分列。完整对比见[新增设备的注册转换](OSR_R88_DEVELOPMENT.html#flow)及[幅度限制与实际纠回](OSR_R88_DEVELOPMENT.html#limit)。

### 全库证据与条件 AUROC

R101 至 R103 使用冻结的 R87 六路输入，同时保留 R76 的无提名入口。各列均可通过 `verify_all` 独立计算完整表，或由 `verify_claim` 按已注册设备名取值。注册时仅使用当轮新支持和上次合法状态。原识别器决定输出设备名，拒识器只改变是否通过。

- R101 的 `named_pool` 按模板拟合真名与留出设备的判别，`uniform_pool` 一列的值对每个提名相同。主列 `prior_pool` 按支持内的命中率给提名分配权重。
- R102 的 `named_nested` 在注册时嵌套留设备和包位置。主列 `nested_split` 另估计已知提名正确及已知错认的证据。推理直接加载已估计参数，无需再次交叉拟合。
- R103 的 `named_moments` 主列 `cross_moment` 根据单条记录对各台设备的响应，排除当前候选后估计其余模板间的六路协方差。第一个对照为 R99 线性版。三个版本的真实单包入口均已在四个前缀重载。

```python
from pathlib import Path
from experiments.osr.named_nested import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r102/osr")
model = Membership.load(root / "state-26.npz")
feature = model.gate.x[-1, 0]  # 已登记样本，仅检查接口
name = model.names[-1]
decision = model.verify_claim(feature, name, space=SPACE)
```

[交互报告中的条件 AUROC](OSR_R88_DEVELOPMENT.html#conditional)分别计算提名正确、提名错误两组与全体未知之间的排序。两项必要值随该阶段关闭拒识时的正确率变化。各版本仍在单接收机开发阶段，尚未达到 P0。

### R124 的地面 PAMF 指纹分支

[R124](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r124/report.md) 用 [地面训练](../experiments/pamf_ground/train.py) 的两个独立进程学习时域与 PA 低层读出。[部署层](../experiments/pamf_ground/features.py) 只加载具名 FP32 参数。[拒识端](../experiments/osr/named_ground.py) 用 `encode` 和 `Extract(deploy_dir, device)` 处理同包原始接收及 DURA，特征空间为 `SPACE`，形状 `162 × 320`。用 `Membership.load` 重载 `osr/state-{n}.npz` 后可验证 `linear_link`、`pamf_metric`、`pamf_open`。权重在运行目录 `deploy/pamf_metric.npz` 与 `deploy/pamf_open.npz`。重载时使用本版权重，禁止从地面记录重建。R88 原分类与默认头保持冻结，实验版未晋级。

### R123 的幅相方向响应

[R123](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r123/report.md) 使用 [named_sensitivity](../experiments/osr/named_sensitivity.py) 的 `Membership`、`SPACE`、`encode` 和 `extract`。输入 `174 × 320`，同包原始接收及 DURA 各计算幅相正负探针。额外 13 行打包两种方向和两条路径的七块原生 C8 均值差分。重载 `r123/osr/state-{n}.npz` 后可查询 `linear_link`、`amplitude_slope` 和 `phase_slope`。原独立 `verify_one` 与已冻结提名的 `verify_claim` 分离。

### R122 的两两投票

[R122](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r122/report.md) 用 [named_vote](../experiments/osr/named_vote.py) 的 `Membership`、`SPACE`、`encode` 和 `extract`。输入为六路 `161 × 320`，状态从 `r122/osr/state-{n}.npz` 加载。三列为 `linear_link`、`soft_vote`、`rank_vote`。每个设备对比较 5×5 个支持包的距离，取各对手中的最小平均分。原始投票允许没有全胜设备，实际拒识继续使用冻结的逐名判别分。

### R121 的方向方差

[R121](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r121/report.md) 使用 [named_projected](../experiments/osr/named_projected.py) 的 `Membership`、`SPACE`、`encode`、`extract`，复用六路 `161 × 320` 特征。重载 `r121/osr/state-{n}.npz` 后三列为 `linear_link`、`pooled_spread`、`pair_spread`。两种新增证据基于各设备的核中心和设备内偏差，分别估计全局共享尺度和每条中心连线的波动。扩库时从合法登记支持重新计算。

### R120 的方向约束

[R120](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r120/report.md) 通过 [named_plane](../experiments/osr/named_plane.py) 的 `Membership`、`SPACE`、`encode` 和 `extract` 验证单个输入。复用六路 `161 × 320` 表示和 R88 提名。重载 `r120/osr/state-{n}.npz` 后，三列为 `linear_link`、`neighbor_ratio`、`plane_margin`。对照与主版约束候选的每条支持相对异机的分界，两者的原始响应随新增异机只降不升。最终判定在当前登记库拟合权重后完成。

### R119 的最近异设备半距

[R119](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r119/report.md) 使用 [named_radius](../experiments/osr/named_radius.py) 的 `Membership`、`SPACE`、`encode` 和 `extract`。输入复用六路 `161 × 320`，按 `r119/osr/state-{n}.npz` 载入当前登记前缀。三列为 `linear_link`、`shared_radius`、`local_radius`。模型从当前支持重建各点到最近异机的半距。追加新设备时局部原始响应对旧身份只降不升，最终边界还受当前全局分、竞争者和重新估计的权重影响。

### R118 的交界系数方向

[R118](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r118/report.md) 使用 [named_taper](../experiments/osr/named_taper.py) 的 `Membership`、`SPACE`、`encode` 和 `extract`。输入为 `163 × 320`，末两行分别保存原始接收和同包 DURA 的复系数。形状与 R117 相同，特征空间不同，需按 `r118/osr/state-{n}.npz` 重载。三列为 `linear_link`、`taper_magnitude`、`taper_signed`。后两列分别比较系数模长和保留相对方向的实内积。

### R117 的训练字段交界响应

[R117](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r117/report.md) 通过 [named_boundary](../experiments/osr/named_boundary.py) 的 `Membership`、`SPACE`、`encode` 和 `extract` 提供单包验证。输入为 `163 × 320`。末两行分别由同一包的原接收和 DURA 输出计算，重载 `r117/osr/state-{n}.npz` 后按 `linear_link`、`window_match`、`edge_match` 取三列。第 2、3 列分别增加实测交界窗和留窗预测残差。无提名时仍按独立 `verify_one` 处理。固定 R88 只提供身份名，后两列均未使用此前任何查询。

### R116 的六路质量方向

[R116](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r116/report.md) 使用 [named_nuisance](../experiments/osr/named_nuisance.py) 的 `Membership`、`SPACE`、`encode` 和 `extract`。输入为 R114 对应的 `162 × 320`，按 `r116/osr/state-{n}.npz` 加载。三列为 `linear_link`、`quality_project`、`quality_residual`。后两列对六路支持和单包使用相同的几何变换，当前库的质量方向与匹配矩阵在重载后由当前登记支持计算。

### R115 的候选证据可靠度

[R115](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r115/report.md) 使用 [named_contamination](../experiments/osr/named_contamination.py) 的 `Membership`、`SPACE`、`encode` 和 `extract`，输入为 R114 的 `162 × 320` 特征，对应 `r115/osr/state-{n}.npz`。三列为 `linear_link`、`noise_scale` 和 `noise_mixture`。原 R67 全局分数保持不变，单包前导重复误差控制后两列的候选修正幅度。重载后用 `verify_all` 生成全部注册名的分数，再按名取值。

### R114 的单包质量校准

[R114](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r114/report.md) 使用 [named_quality](../experiments/osr/named_quality.py) 的 `Membership`、`SPACE`、`encode` 和 `extract`。在 R87 的六路后增加一行，其中首元素是未恢复接收前导的重复误差对数，输入共 `162 × 320`。通过 `r114/osr/state-{n}.npz` 读取当前登记库和质量校准。三列为 `linear_link`、`quality_location` 和 `quality_roles`。质量只由当前一包计算，校准范围和回归斜率由对应前缀的注册样本决定。

### R113 的跨包一致性

[R113](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r113/report.md) 使用 [named_repeat](../experiments/osr/named_repeat.py) 的 `Membership`、`SPACE`、`encode` 和 `extract`。输入为与 R110 相同的 `164 × 320` 特征，调用该模块的 `Membership.load` 读取 `r113/osr/state-{n}.npz`。三列 `linear_link`、`within_pair` 和 `repeat_pair` 分别对应 R99 控制、同一支持记录的一致性、同设备不同登记记录的一致性。随机分组的期望和方差按解析公式计算，部署时不需要模拟分组。

### R112 的分组对照

[R112](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r112/report.md) 使用 [named_shuffle](../experiments/osr/named_shuffle.py) 的 `Membership`、`SPACE`、`encode` 和 `extract`。共用 R110 的 `164 × 320` 输入，按 `r112/osr/state-{n}.npz` 加载。三列为 `linear_link`、`library_fit`、`group_gain`。对照库只使用当前合法登记支持，在初次验证时由固定种子和注册顺序重建。四套混合身份只服务于附加的拟合差，对外身份表和提名保持原顺序。

### R111 的整库投影

[R111](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r111/report.md) 使用 [named_library](../experiments/osr/named_library.py) 的 `Membership`、`SPACE`、`encode` 和 `extract`。与 R110 共用 `164 × 320` 特征，状态按版本分别保存。三列为 `linear_link`、`nearest_fit` 和 `library_fit`。最近中心与整库凸包证据都由当前登记库和一个查询独立确定，对同一查询的各个可能提名使用相同新增证据。每次登记或重载后从支持重建白化和标签投影。

### R110 的同包近邻

[R110](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r110/report.md) 使用 [named_neighbor](../experiments/osr/named_neighbor.py) 的 `Membership`、`SPACE`、`encode` 和 `extract`。在 R87 已有六路的基础上追加 3 行原始接收路径的七路 PAMF 坐标，输入为 `164 × 320`。按注册库分别重估七路权重，无需向 R88 请求旧查询，也不依赖 R88 的进程。读取 `r110/osr/state-{n}.npz` 后，`verify_all` 返回按候选排列的 `linear_link`、`free_packet`、`same_packet` 三列，`verify_claim` 只选择给定名字的判定。

### R109 的同阶段否决

[R109](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r109/report.md) 使用 [named_veto](../experiments/osr/named_veto.py) 的 `Membership`、`SPACE` 和 `r109/osr/state-{n}.npz`。输入 `161 × 320`，三列为 `linear_link`、`history_min`、`both_veto`。每个历史前缀内全局和逐名分量都为负，才会给该旧名增加一次否决。当前分数仍须非负。三列均先独立生成所有候选的分数。

### R108 的历史边界

[R108](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r108/report.md) 在 [named_history](../experiments/osr/named_history.py) 中从同一包和当前登记库的各前缀重建旧名分数。输入沿用六路的 `161 × 320`。从本模块导入 `Membership`、`SPACE`，按 `r108/osr/state-{n}.npz` 加载。三列依次为 `linear_link`、`birth_score`、`history_min`。首登和历次最小值都逐名计算。历史指注册库的变化，计算时无须保留过去查询。只有提名保持为同一设备时，交集才保证扩库后不会把旧拒绝改为接受。

### R107 的联合核密度验证

[R107](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r107/report.md) 的独立入口为 [named_smooth](../experiments/osr/named_smooth.py) 中的 `Membership`，使用本模块的 `SPACE` 与 `r107/osr/state-{n}.npz`。同份 practical 观测的两路处理产出 `161 × 320` 特征。单包调用 `verify_all(feature, space=SPACE)` 依次返回 `linear_link`、`shared_smooth`、`class_smooth` 三列。已知注册名时，调用 `verify_claim(feature, name, space=SPACE, arm="class_smooth")`。状态含从本地当前注册支持产生的核中心。四阶段支持依次追加，白化与混合参数按当前库重新估计。

### R106 的六路共同拟合

[R106](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r106/report.md) 用 [named_hull](../experiments/osr/named_hull.py) 的 `Membership` 和 `SPACE` 加载 `r106/osr/state-{n}.npz`。输入回到 R87 的 `161 × 320`，每次注册或重载均从同一设备的五条支持构建联合核。调用 `verify_all(feature, space=SPACE)` 返回每个候选的三列分数，顺序为 `linear_link`、`hull_mean`、`hull_joint`。这三个名称也可作为 `verify_claim` 的 `arm` 参数。末列为本轮预登记主列，尚处开发阶段。

### R105 的单包分离

[R105](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r105/report.md) 在 R104 后追加未恢复和 DURA 两行，输入为 `165 × 320`。从 [named_dc_split](../experiments/osr/named_dc_split.py) 导入 `Membership`、`SPACE`、`encode`、`extract`。调用方式与下一节一致，路径尾号改用 `r105`，主列为 `dc_split`。同一状态可用 `linear_link` 和 `dc_closure` 对照。分离参数只由当前一包估计。四阶段的独立重载和按名取值均已核对。本版保留为负结果。

### R104 的零频证据

[R104](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r104/report.md) 从同一包的未恢复和 DURA 两路各增加一行零频信息。输入为 `163 × 320`，使用 [named_dc](../experiments/osr/named_dc.py) 模块的 `SPACE`、`encode`、`extract`，不沿用只含六路的输入状态。前导片段按接收延迟 24 点和恢复后 0 点处理。每台设备登记 5 条支持，按对应版本建库或重载。

```python
from pathlib import Path
from experiments.osr.named_dc import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r104/osr")
model = Membership.load(root / "state-26.npz")
feature = model.gate.x[-1, 0]  # 已登记样本，仅用于核对入口
options = model.verify_all(feature, space=SPACE)
decision = model.verify_claim(feature, model.names[-1], space=SPACE, arm="dc_closure")
```

三列按顺序为 R99 线性对照、增加零频功率、再增加闭合相位。部署只需对当前单包执行所选入口一次。该版本为物理机制研究对照。零频分量也可能来自接收链路和模拟信道，尚无跨接收机归因证据。

## 策略和模型选择

[同输入 R88 对照](OSR_R88_DEVELOPMENT.html)统一展示 R67 和 R70 至 R124 在同一批 practical 记录上的单点结果。R67 exact_offset 保留为正确接收对照。需要复核子带条件增量和较高拒识率时，参考 [R74 的分段修正](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r74/report.md)。R74 末轮未知拒识 71.04%，已知正确接收 49.68%，没有达到 P0。

两者均可使用 `Membership.load(path)`、`verify_one(feature, space=SPACE, arm=...)` 单包判断，之后才调用 `attach`。R74 对应 `experiments.osr.growth_sign`，主列 `signed_gain`。使用该模块的 extract 和 encode，对合法的目标接收和 DURA 两路生成含中心频点的输入。沿用 R67 原特征时不可直接载入 R74 状态。首次和后续 register 都需给出本批设备名、不透明 ID 及该批 5-shot 特征，首轮给出原 r47 参数表，后续提供上次的 Membership 状态。N607 上各版的四个快照位于报告列出的原输出根 `osr/state-{6,11,16,26}.npz`。模型选择和重载不依赖目标查询。旧版接口继续保留下文。

### R75 至 R124 的验证入口

以下均为研究对照。域适应和增量注册固定使用 SCALR R88 neighbor，独立拒识器可切换。每次加载与该模块匹配的状态，无提名路线单包判断后附上设备名，候选路线先独立打好全部分数，再按 R88 的提名选取。

|版本|Python 模块（位于 `experiments.osr`）|默认验证列|比较内容|
|---|---|---|---|
|[R75](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r75/report.md)|`role_mixture`|`role_mixture`|旧库、当批和未知的三组证据|
|[R76](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r76/report.md)|`partial_identity`|`partial_linked`|两个核对同一身份的偏相关|
|[R77](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r77/report.md)|`template_density`|`template_pairs`|共享和逐模板密度|
|[R78](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r78/report.md)|`field_projector`|`field_full`|跨字段相对能量与复相位|
|[R79](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r79/report.md)|`profile_gap`|`profile_gap`|共同身份约束对峰值总分的影响|
|[R80](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r80/report.md)|`temporal_gram`|`temporal_both`|时域与功放的包内时间关系|
|[R81](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r81/report.md)|`angular_depth`|`angular_joint`|频带与 PAMF 双核的同设备角度|
|[R82](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r82/report.md)|`angular_offset`|`double_center`|模板与当前单包的双侧角度校正|
|[R83](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r83/report.md)|`angular_signature`|`angular_signature`|本机增量和整库角度向量匹配|
|[R84](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r84/report.md)|`candidate_strength`|`claim_mean`|按内部候选保留双核验证强度|
|[R85](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r85/report.md)|`local_activation`|`patch_linked`|同一包的重复段、后段及同模板验证|
|[R86](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r86/report.md)|`phase_anchor`|`anchor_linked`|以局部 IQ 为参考的 C8 一阶谐波|
|[R87](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r87/report.md)|`six_response`|`six_linked`|六项原始偏相关同模板合并|
|[R88](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r88/report.md)|`support_alignment`|`align_joint`|OSR r88 支持内非负核对齐|
|[R89](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r89/report.md)|`named_support`|`named_plus`|按外部设备名验证，保留 R76 独立判定|
|[R90](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r90/report.md)|`named_tail`|`named_linear`|按名验证增量的正、负方向限幅对照|
|[R91](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r91/report.md)|`named_proxy`|`proxy_pair`|候选及备选联合校准|
|[R92](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r92/report.md)|`named_mixture`|`known_mixture`|已知双分量混合|
|[R93](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r93/report.md)|`named_cost`|`balanced_cost`|正确身份代价归一化|
|[R94](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r94/report.md)|`named_overlap`|`residual_pair`|模板重叠扣除|
|[R95](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r95/report.md)|`named_scatter`|`scatter_pair`|逐包低秩协方差|
|[R96](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r96/report.md)|`named_views`|`joint_pair`|六路联合判别|
|[R97](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r97/report.md)|`named_change`|`conditional_change`|注册前后条件增量|
|[R98](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r98/report.md)|`named_age`|`age_prior`|新旧提名频率修正|
|[R99](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r99/report.md)|`named_link`|`linear_link`|六路线性修正|
|[R100](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r100/report.md)|`named_direct`|`direct_change`|移除 R67 的动态验证|
|[R101](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r101/report.md)|`named_pool`|`prior_pool`|按候选命中率混合|
|[R102](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r102/report.md)|`named_nested`|`nested_split`|嵌套留出与错认分量|
|[R103](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r103/report.md)|`named_moments`|`cross_moment`|备选模板六路协方差|
|[R104](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r104/report.md)|`named_dc`|`dc_closure`|零频功率和闭合相位|
|[R105](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r105/report.md)|`named_dc_split`|`dc_split`|固定偏移分离|
|[R106](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r106/report.md)|`named_hull`|`hull_joint`|六路共用凸组合|
|[R107](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r107/report.md)|`named_smooth`|`class_smooth`|分组残差平滑|
|[R108](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r108/report.md)|`named_history`|`history_min`|历次边界交集|
|[R109](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r109/report.md)|`named_veto`|`both_veto`|历史双负否决|
|[R110](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r110/report.md)|`named_neighbor`|`same_packet`|同包近邻|
|[R111](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r111/report.md)|`named_library`|`library_fit`|整库凸包|
|[R112](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r112/report.md)|`named_shuffle`|`group_gain`|打散身份拟合差|
|[R113](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r113/report.md)|`named_repeat`|`repeat_pair`|跨包一致性|
|[R114](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r114/report.md)|`named_quality`|`quality_roles`|设备内质量回归|
|[R115](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r115/report.md)|`named_contamination`|`noise_mixture`|污染似然比|
|[R116](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r116/report.md)|`named_nuisance`|`quality_residual`|六路质量位移回归|
|[R117](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r117/report.md)|`named_boundary`|`edge_match`|交界残差|
|[R118](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r118/report.md)|`named_taper`|`taper_signed`|交界系数方向|
|[R119](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r119/report.md)|`named_radius`|`local_radius`|局部半径|
|[R120](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r120/report.md)|`named_plane`|`plane_margin`|方向约束|
|[R121](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r121/report.md)|`named_projected`|`pair_spread`|方向方差|
|[R122](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r122/report.md)|`named_vote`|`rank_vote`|逐包投票|
|[R123](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r123/report.md)|`named_sensitivity`|`phase_slope`|幅相方向响应|
|[R124](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r124/report.md)|`named_ground`|`pamf_open`|地面跨域指纹|

```python
from pathlib import Path
from experiments.osr.profile_gap import Membership, SPACE

run = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r79")
verifier = Membership.load(run / "osr/state-26.npz")
result = verifier.verify_one(verifier.gate.x[0, 0], space=SPACE)
print(result["arm"], result["accepted"], result["margin"])
```

示例用第一条注册特征检查接口。联测时换成该版本的单包编码，调用 `verifier.attach(result, r88_name)` 接入提名。R78 和 R79 的输入额外包含三个时段在相同频点的投影，状态中还保存支持估计的尺度。R79 复用 R78 的未判定证据以加快对照，在线接口从单条输入重新计算。R80 从两个分支的 64 个时间位置计算新的相似性矩阵，需要用对应的编码器和状态。各轮包时延、离线复算成本和错误变化见对应报告。

### 重放注册支持对齐权重

OSR r88 只接收六路注册特征和已有参数表。与 SCALR R88 的编号相同，两者单独保存状态。下例从本机重载最后一次注册状态，打印每个前缀的联合权重。六项顺序为频带、PAMF 嵌入、重复段、后段、一阶幅度、相对复响应。

```python
from pathlib import Path
from experiments.osr.support_alignment import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r88")
model = Membership.load(folder / "osr/state-26.npz")
for n in model.gate.counts:
    print(n, model.gate.params[f"align_{n}"][1].round(4))

decision = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(decision["arm"], decision["accepted"])
```

示例的最后两行以登记特征做接口检查。实际推理用当前单包的六路编码，默认列 `align_joint`。可显式指定 `six_linked` 复核等权对照。随后调用 `model.attach(decision, name)` 接入外部提名。切换到这种输入空间时，需从当期合法目标支持重新构建对应状态，保留 R76、R85 和 R86 的各自版本。该版仍为开发候选。

## 历史版本 R17B

以下内容保留历史实现和原有证据。旧版 [SCALR R17B](PAMF_PHASE2_SCALR_CONTINUOUS_20261213.md) 仅供追溯。

[r44 注册重放](#从源端参数独立注册和增量更新) · [接口实现](../experiments/osr/portable.py) · [R17B 适配器](../experiments/osr/r17_adapter.py) · [独立执行入口](../experiments/osr/separate_predict.py) · [后置对齐](../experiments/osr/join_outputs.py) · [r21 实测](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r21/report.md) · [交互表](OSR_DEVELOPMENT_20261226.html)

## 两个模块如何协作

|模块|允许的输入|状态和输出|
|---|---|---|
|拒识 OSR|独立冻结的前端、当前合法注册支持、单条 IQ 的固定特征|每类支持、历次准入边界、匹配参数、身份名和支持 ID。输出分数、接收与否及独立匹配证据|
|R17B 提名|本模块前端、相同合法注册支持、单条 IQ|每次用当前注册前缀重建分类器，追加阶段调用连续注册 full。输出提名、分类分数、拼接前证据|
|联测与应用|单条记录标识、当期设备名、拒识决定和可选提名|接收时显示提名，拒绝时输出空。离线完整锁定后才连接评分真值|

令 h_j 为独立匹配器给出的第 j 个已注册设备分数。全局成员分为 logmeanexp(h) 减去当前支持交叉拟合的阈值。重放每个历史前缀时，当前成员分须非负。若原来已接收，保留当前判断；若原来被拒绝，仅在本批峰值胜出、且新组与旧组的相对证据通过准入门槛时放行。主版相对证据取 B−log(1+exp A)，A、B 分别为旧组和本批的 logmeanexp。通过删真类重放支持，按旧支持总数的 2% 向下取整分配准入名额。[推导与配对对照](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r19/report.md) 给出每次实际的超限与误伤。这个经验预算只约束支持侧模拟事件。

## 独立重载和验证

在 OSR 工作树根目录运行。权重和带物理 ID 的本地状态放在项目的 local_artifacts 中。生产包输入由 [fusion.extract](../experiments/osr/fusion.py) 生成。以下示例从真实状态取一条已有支持检查接口，性能结果来自独立查询评分。

```python
from pathlib import Path
from experiments.osr.portable import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r21")
model = Membership.load(root / "osr/state-26.npz")
feature = model.gate.x[0, 0]
decision = model.verify_one(feature, space=SPACE)
print(decision["accepted"], decision["margin"])
```

实际单包由同一份 2×256 的原始受扰 IQ 和固定 DURA R69 的恢复结果组成。两路通过冻结三视图 PAMF 与固定源端映射，生成 43×320 特征。前端标识为 `pamf-f0-2701-orbit-cca-r69-paired-v1`。源映射的存储目录沿用原发布名称，未读旧的目标分类器。拒识使用的是适应前的固定特征。更换提名网络、域适应方法、分类头或分类列顺序时，拒识参数、门限和前缀状态保持原值。若更换拒识前端本身，需另记版本并从合法支持重建匹配和校准状态。

```python
from experiments.osr.fusion import extract

feature = extract(raw_iq, restored_iq, frozen_encoder)[0]
decision = model.verify_one(feature, space=SPACE)
result = model.attach(decision, proposed_device_name)
```

两份 IQ 输入的首维为批大小。frozen_encoder(iq, restored) 返回固定源映射和原生特征，见执行入口中的 encoder。attach 是可选的结果展示步骤，接收设备名，支持不同分类列顺序。输出的 correct、wrong、unknown 基于全局类分构成概率代理，未作跨日概率保证。最终拒识按独立重放的 margin≥0 判断。

## 注册调用

新设备按各自五条支持组织为 `[新增设备数,5,43,320]`，支持 ID 按设备顺序展开。仅在注册获准时读取该批支持。设备名、物理记录和特征版本要与当前注册库一致。已拒查询不进入注册。

```python
updated = Membership.register(new_names, new_ids, support_features,
                              previous=model, space=SPACE)
updated.save(new_state_path)
```

第一次登记用 `previous=None`，从源端冻结的 r16 匹配参数传入 `params`，后续由前一状态继承。当前准入规则要求每批至少两台设备，用于删真类后仍保留可比较的组。完整单次加载不依赖其他阶段的文件。R17B 可单独通过 `R17B.load(root / "dura/state-26.npz")` 从该路径合法支持重放自身注册链。拒识校准与判定均不调用它。

## 证据和限制

[逐阶段核验](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r21/results/independence.csv) 使用每轮 1728 条实际记录重放。无提名、原始与恢复 R17B 提名、身份列倒序，四阶段八个方案共 55296 个拒识分完全一致。26 类时，两条路径有 939 个不同提名，切换到恢复分支净多接对 101 条已知。拒识率均为 48.125%。主版仍未达到 P0。

末轮独立拒识状态 7181208 字节，支持特征提取与注册分别为 1.002 和 0.174 秒。合成单包中位 323.95 ms，含恢复、两次 PAMF 和验证。独立分类路径另测，各自含前端。只涵盖单 RX、单顺序、单种子、5-shot 开发条件，未完成独立确认。

## r22 和 r23 的独立接口

两轮均使用同一批注册身份与 r21 的两份 R17B 提名，只更新拒识侧。r22 使用 `experiments.osr.spectral.Membership`，r23 使用 `experiments.osr.admission.Membership`。各自从同模块导入 SPACE。二者共享 55×320 的短训练字段增强前端，门限和状态版本分别保存。r21 的 43×320 输入仍由原 portable 接口处理。

```python
from pathlib import Path
from experiments.osr.admission import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r23")
module = Membership.load(root / "osr/state-26.npz")
record = module.gate.x[0, 0]
decision = module.verify_one(record, space=SPACE)
print(decision["arm"], decision["accepted"], decision["margin"])
```

该示例只重载注册状态并测试单条接口。部署时用 `experiments.osr.spectral.extract(raw,restored,encoder)` 生成待验证记录。r23 重用 r22 的单包证据和合法支持，不接受域适应后的分类分数作为独立验证输入。r23 主版为 consensus，单设备赔率 peak_event 是同轮对照。两者都未达到 P0。见 [四频点实测](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r22/report.md)、[新增准入与历史保留上限](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r23/report.md)。

## r24 和 r25 的撤销与接替

两轮的独立前端都沿用 r22。r24 在每个新注册阶段重新检查旧赢家的竞争证据。r25 保持当前竞争分复核，在两套证据指向同一本批新设备、且匹配强度达标时允许接替。这里的“接替”只改变独立拒识器的接收决定，实际分类提名始终由 R17B 提供。复核和再次准入均只基于当前一包，不保留拒绝查询。

|运行|加载模块|默认臂|状态目录|
|---|---|---|---|
|[r24](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r24/report.md)|`experiments.osr.revocation`|renew_both|`local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r24/osr`|
|[r25](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r25/report.md)|`experiments.osr.handover`|handover_replay|`local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r25/osr`|

```python
from pathlib import Path
from experiments.osr import handover, revocation

base = Path("E:/type10-7/local_artifacts")
for suffix, api in [("24", revocation), ("25", handover)]:
    folder = base / ("20261226-phase2-osr-continual-wisig-s2026092701-r" + suffix)
    model = api.Membership.load(folder / "osr/state-26.npz")
    result = model.verify_one(model.gate.x[0, 0], space=api.SPACE)
    print(result["version"], result["arm"], result["margin"])
```

示例中的注册特征仅检查接口。完整单包输入、可选身份展示与新增支持排列同前。r25 在 r24 当前竞争分撤销版上挽回了 36 条恢复提名正确记录，同时多放行了 20 条未知。两个版本均仅为开发方案，尚未满足 P0。

## r26 观测窗残差

[第 26 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r26/report.md) 改变了独立前端。原有分类器保持 R17B，独立拒识端以原始与恢复波形中相同的六个短周期作为参考，对三个互不重叠的 20 点窗口分别提取残差。前端入口为 `experiments.osr.window.extract(raw,restored,encoder)`，输出每包 79×320。此状态与 r22 至 r25 的 55×320 版本分开保存。

```python
from pathlib import Path
from experiments.osr.window import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r26")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], check["margin"])
```

这是只用已注册特征测试重载的示例，部署时改用当前包的独立前端特征。窗口组默认 first_event，只是事前登记的实验主版。其末阶段 AUROC 72.85%，未超过固定基准。各方案共用相同 R17B 提名，不依据本面板替换验证模型。

## r27 交错周期编码器

[第 27 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r27/report.md) 的独立拒识器在每包原 55 行描述符上追加 10 行训练好的嵌入，输入共 65×320。原始和 DURA 信号都来自同一条记录。前端调用 `extractor(raw, restored, encoder)`，其中 `encoder` 是前文的冻结 PAMF 和源端映射函数。部署时单包数组形状为 1×2×256，取返回数组首项送入 `verify_one`。适应和增量分类器均可另行更换。若更换独立前端或其坐标系，需重新构造对应的合法注册统计。

```python
from pathlib import Path
from experiments.osr.twins import Extract, Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r27")
extractor = Extract(folder / "source-paired", "cpu")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], check["margin"])
```

重载示例使用已登记特征做接口检查。实际使用时传入当前包的特征。拒识主版为 open_event，末轮拒识 51.67%。自监督网络倾向识别同次发射，跨日验证仍弱，当前仅用于研究。

## r28 多包身份对比

[第 28 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r28/report.md) 仍用 65×320 的单包描述符，编码器改为同日和跨日匹配训练。模型与支持空间有独立版本标识，加载时会检查。独立训练和注册入口不需要域适应或增量分类器。给定冻结前端函数 `encoder` 和同一条信号的两份 1×2×256 输入，可对 `extractor(raw, restored, encoder)[0]` 直接验证。

```python
from pathlib import Path
from experiments.osr.calendar import Extract, Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r28")
extractor = Extract(folder / "source-paired", "cpu")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], check["margin"])
```

上例只重载和检查单条接口。默认 cross_event 以跨日证据更新准入边界。可用 `model.gate.audit[-1, 3]` 检查当前轮旧类重放数、合格负例、预算、实际开放、追加支持数、合格正例、正例容忍和实际误伤。末轮误伤 8/12，性能未达标。

## r29 注册分数校准

[第 29 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r29/report.md) 复用 r28 前端，额外保存每台设备注册时的校准系数。每批仅用当期合法支持拟合新映射，再更新接收门限，保留旧设备系数。下例用已登记特征确认独立重载和可选提名。实际判定时改用 `extractor(raw, restored, encoder)[0]`。

```python
from pathlib import Path
from experiments.osr.calibration import Extract, Membership, SPACE

base = Path("E:/type10-7/local_artifacts")
extractor = Extract(base / "20261226-phase2-osr-continual-wisig-s2026092701-r28/source-paired", "cpu")
model = Membership.load(base / "20261226-phase2-osr-continual-wisig-s2026092701-r29/osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
shown = model.attach(check, model.names[0])
assert check["accepted"] == shown["accepted"]
print(check["version"], check["arm"], model.gate.params["coeff"][-1, 1])
```

`coeff` 每行对应一个注册设备，分别保存单分数和双分数校准的原分权重、跨日权重、截距。该版本与 r28 共享特征空间，状态文件必须用各自的类加载。本版末轮已知接收 75.88%、未知拒识 57.92%，尚为研究状态。

## r30 双训练字段响应

[第 30 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r30/report.md) 采用同一条观测的两段训练字段。独立前端 `experiments.osr.tangent.extract(raw, restored, encoder)` 按本次冻结的受扰和 DURA 契约分别使用 24、0 点偏移，返回每包 67×320。此处 24 点是对合法训练数据的核对结果，只适用于匹配的模拟链路。变更上游时先检查信号时窗与特征空间，分类提名模块可独立换用。

```python
from pathlib import Path
from experiments.osr.tangent import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r30")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], check["margin"])
```

重载示例只用注册特征测试接口，部署时传入当前包的独立特征。主版 combined_event 组合线性响应、投影失真和四频点证据，仍处于开发阶段。

## r31 已注册设备的顺序轮换

[第 31 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r31/report.md) 复用 r22 的独立输入 55×320，每次扩库在当前合法支持内重建虚拟顺序，更新门限。主版 protected 限制原来已拒绝的信号，只有本批出现胜出证据且轮换后通过时才可开放。分类器的注册顺序和分类提名均独立。

```python
from pathlib import Path
from experiments.osr.order import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r31")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], model.gate.params["orders_26"].shape)
```

示例只验证状态。单条输入由 `experiments.osr.order.extract(raw, restored, encoder)` 的首项提供。末轮的 47 行虚拟顺序包含 1 个反转新增、20 个轮换新增、26 个轮换全库。实际支持始终按原顺序载入。主版会增加未知误收，仅作研究。

## r32 新赢家提前入库与移除

[第 32 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r32/report.md) 沿用 r22 的 55×320 输入，比较本批最强模板处在虚拟初始组和移除它后的接收裕量。只用当期支持估计额外开放限额，原来的接收决定全部保留。下面用已注册记录做单条接口检查。

```python
from pathlib import Path
from experiments.osr.removal import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r32")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], model.gate.params["rule_26"][-1])
```

实际使用 `experiments.osr.removal.extract(raw, restored, encoder)[0]` 作为当前包特征。rule_26 末行依次表示门限、是否免限、探针数、合格模拟未知数、预算、实际开放数。末轮额外未知误收 26 条，当前版本用于分析补充放行的风险。

## r33 模板端点复核

[第 33 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r33/report.md) 用所有当期合法支持更新逐设备的同机最低、异机最高以及保护同机留一探针的中点。在 r32 的接收上独立复核，当前模板是否更换由匹配器决定，分类提名不影响判定。

```python
from pathlib import Path
from experiments.osr.endpoint import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r33")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], model.gate.params["edges_26"].shape)
```

测试重载后，用 `experiments.osr.endpoint.extract(raw, restored, encoder)[0]` 验证真实单包。每行分别保存同机最低分、异机最高分和中点方案的门限。有间隙的留一支持仍遇到跨天误拒，此版本未满足部署要求。

## r34 源端波动校正

[第 34 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r34/report.md) 的独立前端从 r22 的原 55 行加上 16 个原生分支各两组投影，输出每包 87×320。投影矩阵只用源样本估计，注册后使用保存的匹配表和校准状态。

```python
from pathlib import Path
from experiments.osr.precision import Extract, Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r34")
extractor = Extract(folder / "source-paired")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], extractor.maps.shape)
```

示例只检查重载。实际单包输入为 `extractor(raw, restored, encoder)[0]`。映射只使用两条同步路径的冻结原生分支。主版 day_event 增加了末批联合成功，也增加了未知误收，仍限开发使用。

## r35 参考设备响应

[第 35 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r35/report.md) 使用 r22 的同一组 55×320 输入特征。前六台是固定参考，后续注册只追加。验证首批设备时去掉设备本身的参考列，后来加入的设备可使用六台参考。分类器可单独替换。原六台的支持和顺序是本版拒识状态的一部分。

```python
from pathlib import Path
from experiments.osr.relative import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r35")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], check["margin"])
```

这里用已登记记录检查接口。实际验证传入 `experiments.osr.relative.extract(raw, restored, encoder)[0]`。权重和统计均随注册状态保存。主版 combined_event，直接分和参考响应联合。当前开发面板尚未达到 P0。

## r36 平均偏移和中心化差异

[第 36 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r36/report.md) 用前六台设备作为固定参考，与 r35 共享 55×320 特征。主版 shape_event 取每个参考响应维度在不同参考上的差值方差，并加入直接分。本版和 r35 的匹配表与状态各自独立。

```python
from pathlib import Path
from experiments.osr.profile import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r36")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], check["margin"])
```

示例只检查重载。验证真实输入使用 `experiments.osr.profile.extract(raw, restored, encoder)[0]`。末轮 59.17% 的未知拒识和 9.05 个百分点的正确损失仍未达到 P0。

## r37 成对排序

[第 37 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r37/report.md) 用前六台设备作为固定参考，与 r35 共享 55×320 特征。主版 template_event 同时训练绝对匹配与同模板的成对排序，校准仅使用合法的当前支持。本版和 r35 的匹配表与状态各自独立。

```python
from pathlib import Path
from experiments.osr.ranking import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r37")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], check["margin"])
```

示例只检查重载。验证真实输入使用 `experiments.osr.ranking.extract(raw, restored, encoder)[0]`。末轮 56.88% 的未知拒识和 8.89 个百分点的正确损失仍未达到 P0。

## r38 双边滤波

[第 38 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r38/report.md) 用前六台设备作为固定参考，在 r35 的基础上增加原始与恢复波形短字段和留出段。单条特征为 57×320，主版 cross_event 同时对探针和模板滤波，估计和复核分开。新版本需要从合法注册支持重建状态。

```python
from pathlib import Path
from experiments.osr.crossfield import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r38")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], check["margin"])
```

示例只检查重载。验证真实输入使用 `experiments.osr.crossfield.extract(raw, restored, encoder)[0]`。末轮未知拒识 58.13%，恢复正确损失 9.46 个百分点，P0 未通过。

## r39 支持集系数迁移

[第 39 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r39/report.md) 用前六台设备作为固定参考，在 r35 的基础上增加原始与恢复波形短字段和留出段。单条特征为 57×320，主版 shared_event 根据同一组注册支持预测另一段波形。r38 与 r39 共用前端特征空间，各自使用独立的版本、判定表和动态边界。仅更改外部分类器时可以沿用本状态。

```python
from pathlib import Path
from experiments.osr.support_transfer import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r39")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], check["margin"])
```

示例只检查重载。验证真实输入使用 `experiments.osr.support_transfer.extract(raw, restored, encoder)[0]`。末轮未知拒识 58.13%，恢复正确损失 10.42 个百分点，P0 未通过。

## r40 成组负例竞争

[第 40 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r40/report.md) 采用 r35 的 55×320 特征输入。主版 probe_list_event 以一条探针对五个非本机模板作为一次竞争。仅更改外部分类器时可以沿用本状态。

```python
from pathlib import Path
from experiments.osr.competition import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r40")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], check["margin"])
```

示例只检查重载。验证真实输入使用 `experiments.osr.competition.extract(raw, restored, encoder)[0]`。末轮未知拒识 55.42%，恢复正确损失 9.13 个百分点，P0 未通过。

## r41 误匹配条件残差

[第 41 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r41/report.md) 采用 r35 的 55×320 特征输入。主版 conditional_event 估计其他模板能解释的响应。边际版 marginal_event 只做逐模板标准化。每次注册在当时的合法支持上重建统计量，并按阶段保存历史映射。仅更改外部分类器时可以沿用本状态。

```python
from pathlib import Path
from experiments.osr.conditional import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r41")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], check["margin"])
```

示例只检查重载。验证真实输入使用 `experiments.osr.conditional.extract(raw, restored, encoder)[0]`。末轮未知拒识 42.29%，恢复正确损失 12.18 个百分点，P0 未通过。

## r42 整组设备响应匹配

[第 42 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r42/report.md) 采用 r35 的 55×320 特征输入。主版 whitened_event 匹配设备对所有注册模板的响应向量，并使用背景协方差白化。普通版 pattern_event 保留同一响应向量并使用单位阵。每次注册在当时的合法支持上重建统计量，并按阶段保存历史映射。仅更改外部分类器时可以沿用本状态。

```python
from pathlib import Path
from experiments.osr.signature import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r42")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], check["margin"])
```

示例只检查重载。验证真实输入使用 `experiments.osr.signature.extract(raw, restored, encoder)[0]`。末轮未知拒识 60.625%，恢复正确损失 15.87 个百分点，P0 未通过。

## r43 短训练字段相位变化

[第 43 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r43/report.md) 将原始和恢复波形的相位轨迹加入 r35，输入形状 57×320。主版 signed_event 保留频点方向，偶对称对照为 even_event。前端空间已更新，需要用合法支持重建状态。仅更改外部分类器时可以沿用本状态。

```python
from pathlib import Path
from experiments.osr.slope import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r43")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], check["margin"])
```

示例只检查重载。验证真实输入使用 `experiments.osr.slope.extract(raw, restored, encoder)[0]`。末轮未知拒识 58.75%，恢复正确损失 10.90 个百分点，P0 未通过。

## r44 重复测量距离

[第 44 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r44/report.md) 从原始和恢复波形中按时间平衡的两组周期估计谱特征。主版 replicate_event 保留估计误差修正后的有符号距离，pooled_event 使用两组特征均值的平方距离。形状仍为 57×320，但输入空间与 r43 不兼容，注册状态需由本版提取器重建。仅更改外部分类器时可以沿用本状态。

```python
from pathlib import Path
from experiments.osr.replicates import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r44")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], check["margin"])
```

示例只检查重载。验证真实输入使用 `experiments.osr.replicates.extract(raw, restored, encoder)[0]`。末轮未知拒识 58.125%，恢复正确损失 9.13 个百分点，P0 仍未通过。

### 从源端参数独立注册和增量更新

本例只依赖 [r44 拒识器](../experiments/osr/replicates.py)、本版的源端表和合法支持。第一批传入源参数，随后只向前一版追加本批新设备。实际接入时将示例中按批切出的设备名、物理 ID 和特征换成当期获准的注册资料，特征形状为 `[新增设备数,5,57,320]`。当前实现每批至少需要两台。域适应与增量分类可以独立更新。若注册集合发生变化，两边应使用同一批获准设备和标识，联测时按设备名对齐。若更换了拒识器前端或特征定义，则另建拒识状态。

下面从保存的状态中只取本批注册数据进行重放，用完整快照作对照。单包拒识完成后逐个切换提名，只改变展示的候选和相应的身份统计。请在 OSR 工作树根目录的独立 Python 进程中运行。

```python
from pathlib import Path
import sys
import numpy as np
from experiments.osr.replicates import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r44")
with np.load(folder / "source-paired/basis.npz", allow_pickle=False) as f:
    params = {"table": f["table"]}

previous = None
for n in (6, 11, 16, 26):
    frozen = Membership.load(folder / f"osr/state-{n}.npz")
    i = 0 if previous is None else len(previous.names)
    updated = Membership.register(
        frozen.names[i:], frozen.ids[5*i:], frozen.gate.x[i:],
        previous=previous, params=params if i == 0 else None, space=SPACE,
    )
    assert updated.names == frozen.names and updated.ids == frozen.ids
    np.testing.assert_array_equal(updated.gate.x, frozen.gate.x)
    np.testing.assert_allclose(updated.gate.cuts, frozen.gate.cuts, rtol=0, atol=1e-10)
    probes = frozen.gate.x.reshape(5*n, 57, 320)
    a, _ = updated.scores(probes, space=SPACE)
    b, _ = frozen.scores(probes, space=SPACE)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(a >= 0, b >= 0)
    d = updated.verify_one(probes[-1], space=SPACE)
    for name in reversed(updated.names):
        merged = updated.attach(d, name)
        assert (merged["accepted"], merged["margin"]) == (d["accepted"], d["margin"])
    print(n, a.size, np.max(abs(updated.gate.cuts-frozen.gate.cuts)), np.max(abs(a-b)))
    previous = updated

assert not any("scalr" in k.lower() or "r17_adapter" in k for k in sys.modules)
```

实测四阶段共比较 2360 个分数，包含八种拒识配置和各阶段全部注册支持。Windows 本地重放与 N607 保存的阈值最大绝对差约为 8.88×10⁻¹⁵，分数约为 7.11×10⁻¹⁵，接收与拒绝完全一致。每个阶段另取一条支持作为单包示例，依次连接该阶段所有提名，合计 59 次，拒识决定和分数均未变化。这是独立性检查，跨日开集表现见[第 44 轮独立评分](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r44/report.md)。

## r45 WiSig 专用镜像对照

[第 45 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r45/report.md) 的镜像项依赖 WiSig 短训练频点，只作为专用对照。拒识独立于提名，注册使用本版参数与特征。与 r44 维数相同，输入空间已更改。下列代码仅检查状态重载。

```python
from pathlib import Path
from experiments.osr.mirror import Membership, SPACE

folder = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r45")
model = Membership.load(folder / "osr/state-26.npz")
check = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(check["version"], check["arm"], check["margin"])
```

真实输入入口为 `experiments.osr.mirror.extract(raw, restored, encoder)[0]`，支持重放使用 r44 示例时须改为本版导入路径和目录。镜像统计依赖特定导频，LoRa 应使用通用接口和自身源端状态。

## WiSig 和 LoRa 的同一单包接口

[双波形试验](../automation_reports/CV-SincNet/20261226-phase2-osr-shared-waveform-s2026092701-r01/report.md) · [按方向比较](../automation_reports/CV-SincNet/20261226-phase2-osr-shared-waveform-s2026092701-r01/compare.html) · [实现](../experiments/osr/frames.py)

从项目 OSR 工作树运行下列代码。每条记录使用一维复数数组。注册特征由本模块自动计算。LoRa Full 每包长 8192，WiSig G10 长 256。状态包含各自的设备和注册支持，两边使用同一算法，各自创建状态。下例以合成数据说明调用方式，末尾读回两个真实状态。

```python
from pathlib import Path
import numpy as np
from experiments.osr.frames import State, register

rng = np.random.default_rng(7)
def packets(n):
    return rng.normal(size=(n, 5, 8192)) + 1j * rng.normal(size=(n, 5, 8192))

prior = register(("a", "b"), list(range(10)), packets(2))
current = register(("c", "d"), list(range(10, 20)), packets(2), previous=prior)
print(current.verify_one(packets(1)[0, 0]))
root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-shared-waveform-s2026092701-r01")
for p in ("lora/0/state-8.npz", "wisig/1/state-4.npz"):
    model = State.load(root / p)
    print(model.length, model.sizes)
```

实际注册时传入真实且互斥的物理 ID，首次至少两台，每台五条。新状态用 `current.save(path)` 写入未占用路径。每次 `verify_one` 只接收单包和可选拒识规则，判定后再接入外部提名。该源端试验的严格准入拦住了本来希望接收的新设备，尚无部署性能结论。

## 第二轮双波形独立接口

采用 [NumPy 独立包快速上手](OSR_FRAME_QUICKSTART.md) 中的 `osr-frame-2`，比较相对优势与双侧准入。输入仍为单包一维复数，按当前库注册。更换方法版本时须用各自的合法支持重建状态。下列代码从项目 OSR 工作树读取两个真实的末轮模型。

```python
from pathlib import Path
from experiments.osr.frame_margin import State

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-shared-waveform-s2026092701-r02")
for relative in ("lora/0/state-8.npz", "wisig/1/state-4.npz"):
    verifier = State.load(root / relative)
    print(verifier.length, verifier.sizes)
```

[双波形 r02 全部结果](../automation_reports/CV-SincNet/20261226-phase2-osr-shared-waveform-s2026092701-r02/report.md) · [交互表](../automation_reports/CV-SincNet/20261226-phase2-osr-shared-waveform-s2026092701-r02/compare.html) · [先拒后收明细](../automation_reports/CV-SincNet/20261226-phase2-osr-shared-waveform-s2026092701-r02/results/conversion.csv) · [缓存实测](../automation_reports/CV-SincNet/20261226-phase2-osr-shared-waveform-s2026092701-r02/results/cache.csv)

LoRa 先拒后收从 0/960 变为 11/960，最差固定未知误收增加 17.5 个百分点。WiSig 对应为 15/320 和 12.5 个百分点。两者均缺正式双 90% 证据。此接口用于独立开发，闭集联测保留 R17B。

## r46 仅 WiSig 的独立周期验证

[第 46 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r46/report.md) 使用原始 25 MHz、2×256 的受扰 IQ 和同包 DURA R69 输出，经 `experiments.osr.cycle_pair.extract(raw, restored, encoder)[0]` 得到 57×320 输入。编码器仍为适应前的冻结映射。提名身份及其分数均不参与注册和判定。支持不变且拒识前端不变时，可独立更换域适应或分类器，另做匹配联测。下列代码用已登记支持检查重载和单包接口。

```python
from pathlib import Path
from experiments.osr.cycle_pair import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r46")
model = Membership.load(root / "osr/state-26.npz")
decision = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(decision["version"], decision["arm"], decision["margin"])
```

首次注册读取本轮 `source-paired/basis.npz` 的 table，追加时按前面独立注册的示例传入当批设备与五条支持。空间标识 `pamf-f0-2701-r69-wisig-coherence-v1`。P0 未通过。用户已将当前范围限定为 WiSig，双波形历史结果保留，第三轮双波形登记已在发布前停止。

## r47 注册库与上游训练数据的关系

[第 47 轮](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r47/report.md) 的拒识库只存本开集划分的当前注册支持，不添加地面源记录或历史查询。训练阶段使用源端 PAMF、DURA 和冻结特征映射，以及 G10 中 1728 条带标签源记录的原始受扰与恢复表征，学习同机和异机匹配。部署时设备支持、拒识门槛和源端比较器参数共同构成状态。

|字段|来源与作用|
|---|---|
|support、names、ids|目标 RX1-20 的当期注册前缀，初始 30 条，后续 55、80、130 条|
|table|冻结的源端比较器参数，四阶段皆与本轮 basis.npz 内 4×139 表相同|
|cuts、counts、audit|用获准支持做五折留一和设备移除模拟得到的门槛、前缀和计数|
|评估记录|03/15、03/23 每天每台 24 条，共 1728 条，仅逐包读取，未进入注册状态|

```python
from pathlib import Path
from experiments.osr.axis_transfer import Membership, SPACE
import numpy as np

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r47")
with np.load(root / "source-paired/basis.npz", allow_pickle=False) as basis:
    for n in (6, 11, 16, 26):
        model = Membership.load(root / f"osr/state-{n}.npz")
        np.testing.assert_array_equal(model.gate.params["table"], basis["table"])
        assert model.gate.x.shape == (n, 5, 55, 320)
        print(n, len(model.ids), model.verify_one(model.gate.x[0, 0], space=SPACE)["version"])
```

示例仅作重载检查。实际单包使用 `experiments.osr.axis_transfer.extract(raw, restored, encoder)[0]`。R17B 与拒识器仅按同一物理记录及登记集合后置对齐，分类器的候选身份不参与该拒识器的判定。原 Phase2 闭集数据保持原用途。

## r48 只依赖聚合均值的星上中心库

[独立小包说明](OSR_WISIG_COMPACT.md)和[完整实验报告](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r48/report.md)说明两条可独立使用的路径。地面只传冻结的分支均值，或完全省去该文件，初始均值在首批注册时确定。两者共用 [NumPy 入口](../experiments/osr/compact_bank.py)，均不读取逐包源记录，也不保留逐包目标支持。已部署前端权重另外计量。

```python
from pathlib import Path
from experiments.osr.compact_bank import Bank, SPACE
import numpy as np

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r48")
with np.load(root / "aggregate.npz", allow_pickle=False) as f:
    assert str(f["space"]) == SPACE
    for n in (6, 11, 16, 26):
        model = Bank.load(root / f"osr/aggregate-{n}.npz")
        np.testing.assert_array_equal(model.origin, f["origin"])
        assert model.centers.shape == (n, 4288)
        print(len(model.names), model.centers.shape, model.mode)
```

独立压缩包在同目录 wisig-osr-compact.zip，内含代码、说明和均值。真实设备库独立存放。每阶段只需本批新增支持，以前的中心和初始半径保持原值，加入新设备后重新计算与当前邻居的距离上界。接入 R17B 时只使用拒识结果和置信余量，保留上游给出的身份。若域适应改变了特征坐标，需在新空间重新建库。

## r47 历史比较器只带冻结参数上星

需要保留原版分支证据时，可直接使用[冻结比较器接口](../experiments/osr/axis_frozen.py)。此路径与 r48 均值版分开提供。使用原版已训练完成的参数，无需重新训练。其产生过程曾使用 1728 条有标签地面记录。本次导出、重建及计时均未访问地面原始样本、逐条源特征或评测查询。

|输入条件|本次新增的拒识数据|文件字节|
|---|---|---:|
|已有同版 C8 映射及 PAMF、DURA|4×139 个 FP64 匹配系数，净载荷 4448 字节|4712|
|已有 PAMF、DURA，需要 C8 映射|匹配系数和 C8 两路的均值、投影、残差网络，共 96 组映射参数|3443700|
|r48 轻量版已有 PAMF、DURA|16 组 FP32 公共均值|18028|
|r48 星上均值版已有 PAMF、DURA|初始 30 条星上支持求均值|0|

两种 r47 配置使用同一组系数，单独的 4712 字节文件无需在完整参数包之外再次传输。r47 会在星上保留目标设备的支持特征以便计算相似度极值和重新校准。r48 只保存中心和半径。数据大小均不含前端权重、代码或星上本地建立的注册状态。所有路径均保持 R17B 外置，拒识内部的匹配分不改写其提名。

以下示例从已有星上注册快照中取每一批的支持，验证只传冻结参数就能重新完成注册。运行目录为 OSR 工作树。实际上星时以新设备的支持特征代替快照。前端给出当前目标受扰波形、同包恢复波形和各自的 PAMF C8 特征字典后，调用 `frozen.features(raw, restored, raw_c8, restored_c8)`。输出按每台 5 条整理为形状 (新增类数, 5, 55, 320) 的特征。只验一条时取首行即可。地面无需发送星上支持快照。

```python
from pathlib import Path
from experiments.osr.axis_frozen import Frozen, Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r47")
frozen = Frozen(root / "deployment/wisig-osr-r47-parameters.npz")
model = None
for n in (6, 11, 16, 26):
    snapshot = Membership.load(root / f"osr/state-{n}.npz")
    first = 0 if model is None else len(model.names)
    model = frozen.register(snapshot.names[first:], snapshot.ids[5*first:],
                            snapshot.gate.x[first:], previous=model)
    print(n, model.verify_one(snapshot.gate.x[-1, 0], space=SPACE)["version"])
```

如果已有同一版 C8 映射，直接使用原 r47 的 `Membership.register`，首次以 `params={"table": table}` 传入 `source-paired/basis.npz` 的唯一数组。后续只传旧状态和新支持。完整参数包通过 `axis_frozen.export(c8_path, basis_path, output)` 从现有冻结参数导出，不包含原始记录或任何支持、查询、身份名单。旧参数目录名中的 r42 仅用于检查原始特征映射来源。

### 重建和计算开销

在每个阶段，先由当批新增的星上 5-shot 支持重建门限，再与第 47 轮已保存的原版状态逐项核对。对每台支持先计算其相对最初 6 台参考设备的平均响应，缓存为 N×6×47 个 FP64 数。每次追加注册或重载后按当前库重新生成，支持平均响应与查询无关。单条验证只计算新包的响应。下表为本机单线程 NumPy，缓存预热后，取同一批 24 个登记特征交替计时的中位数，不含波形前端与 R17B。

|设备数|当期支持数|核对判定数（含八种规则）|缓存字节|原实现 ms|缓存后 ms|
|---:|---:|---:|---:|---:|---:|
|6|30|240|13536|21.88|10.89|
|11|55|440|24816|32.63|15.07|
|16|80|640|36096|41.97|18.54|
|26|130|1040|58656|61.37|25.26|

四阶段门限最大数值差 8.89×10⁻¹⁵ 以内，2360 个登记判定完全一致。26 类缓存占 57.28 KiB，单包拒识约加速 2.43 倍。重建验证仅说明接口、边界与缓存一致。识别率沿用第 47 轮原有的开发面板，未重新访问查询。该轮预登记主版在 26 类时已知接收 81.97%，未知拒识 55.21%，恢复正确损失 6.57 个百分点。P0 仍未达到。

复现命令为 `python -m tools.verify_osr_axis_deploy <完整参数包路径> <星上状态目录>`。原始运行采用单线程 OPENBLAS、MKL 和 OMP。四阶段支持存在前缀重叠，核对判定数按阶段与规则累加。

## r49 星上类内协方差

[注册实现](../experiments/osr/registration_wccn.py)保留与 r47 一致的 55×320 单包输入，注册状态版本独立。地面只需已有前端映射和 r47 的 4×139 匹配权重。将 5 条星上记录的特征按设备堆叠，调用 `Membership.register(names, ids, features, previous, params, space=SPACE)`。首批 6 台时传 `params={"table": table}`，以后传旧模型和本轮新增身份，params 为 None。需使用本版 Membership，原版 Frozen 的特征提取入口仍可沿用。所有门限都由当前可见支持重建。

```python
from pathlib import Path
from experiments.osr.registration_wccn import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r49")
model = Membership.load(root / "osr/state-26.npz")
result = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(result["arm"], result["version"], model.gate.counts)
```

示例仅核对重载，未把已登记支持计入独立评测。跨日 26 类主版 AUROC 为 73.20%，低于原等权控制。更新后仍需保存前一版的原始决定来核算风险，旧前缀在新坐标重放用于分解变化原因。[第 49 轮结果与开销](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r49/report.md)。

## r50 跨版本新增准入

[跨版本接口](../experiments/osr/versioned_admission.py)与 r49 共用输入特征和地面参数。保存本轮合法星上登记特征、各批设备数和每个版本的校准门槛。保留 26 台时状态约 9.19 MB，较 r49 只增加 7086 字节。单包调用会把同一个输入依次放到各版注册库中判断，不需要其他查询，也没有常驻的评测结果缓存。

```python
from pathlib import Path
from experiments.osr.versioned_admission import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r50")
model = Membership.load(root / "osr/state-26.npz")
decision = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(model.gate.counts, decision["arm"], decision["accepted"])
```

上述登记向量仅作重载示范。实际在线特征来自当前物理记录，使用 r47 的 Frozen.features 提取。注册入口与 r49 调用方式一致，须使用 r50 的 Membership，首次传入 4×139 比较系数。既往版本的判定由可用注册前缀重建。新程序同样允许每批只加一台，此时留类校准中的空批次不贡献新的通过机会。单设备追加已做合成回归，实测增量仍为 5、5、10 台。

[本轮联测](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r50/report.md)的批量证据复用只用于加速研发。单包实测 328.15 ms 含前端与拒识，未计外置提名。16 次新增固定未知误收仍集中在 11→16 类，末轮已知损失超限。保留此版作连续注册对照。

## r51 用既有统计量校正跨日波动

[单包及注册入口](../experiments/osr/day_subspace.py)在星上使用原始与恢复路同一包的 55×320 特征。第一次注册时提供 r47 比较表以及地面已有统计量压缩出的方向和强度。后续只传上一版模型和新增设备的合法 5 条支持。地面只需已有聚合协方差和迹，无需原始样本或逐条源域特征。前端模型参照 r47 的 Frozen.features。每个注册库已包含重新加载所需的拒识参数，独立日期包只用于初始建库。

```python
from pathlib import Path
import numpy as np
from experiments.osr.day_subspace import Membership, SPACE, check

base = Path("E:/type10-7/local_artifacts")
root = base / "20261226-phase2-osr-continual-wisig-s2026092701-r51"
basis = base / "20261226-phase2-osr-continual-wisig-s2026092701-r47" / "source-paired/basis.npz"
with np.load(root / "day_axes.npz", allow_pickle=False) as gap, np.load(basis, allow_pickle=False) as source:
    assert str(gap["space"]) == SPACE and int(gap["seed"]) == 2026092701
    params = dict(axes=gap["axes"], strength=gap["strength"], table=source["table"])
    check(params)
model = Membership.load(root / "osr/state-26.npz")
for k, v in params.items():
    np.testing.assert_array_equal(model.gate.params[k], v)
print(model.gate.counts, model.verify_one(model.gate.x[0,0], space=SPACE)["version"])
```

示例用已注册特征核对重载。首次调用 `Membership.register(names, ids, features, params=params, space=SPACE)`，后续使用 `previous=model` 并省去 params。判定时仅输入当前单包特征。参数包净载荷 826368 字节，压缩后 584590 字节，比较器另计。26 台时状态 10008176 字节。单包时延与数据口径见[四阶段实测](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r51/report.md)，闭集身份和成员判断的区别见[同包诊断](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r51/modules.md)。

## r52 保护登记中心差异

[注册和验证接口](../experiments/osr/identity_guard.py)与 r51 需要相同的地面参数。星上按当前支持重新计算保护方向，不增加地面传输。旧模板的度量和门限可能随注册改变，各版本需分别保存。下例仅用已登记特征核对独立重载。

```python
from pathlib import Path
import numpy as np
from experiments.osr.identity_guard import Membership, SPACE, summary

base = Path("E:/type10-7/local_artifacts")
params = summary(base / "20261226-phase2-osr-continual-wisig-s2026092701-r51/day_axes.npz", 2026092701)
with np.load(base / "20261226-phase2-osr-continual-wisig-s2026092701-r47/source-paired/basis.npz", allow_pickle=False) as f:
    params["table"] = f["table"]
model = Membership.load(base / "20261226-phase2-osr-continual-wisig-s2026092701-r52/osr/state-26.npz")
for k,v in params.items():
    np.testing.assert_array_equal(model.gate.params[k],v)
print(model.gate.counts, model.verify_one(model.gate.x[0,0], space=SPACE)["arm"])
```

首批注册通过本版 `Membership.register` 传入 params，后续只传新增设备支持与 previous，单包始终使用当前前端。r52 的附加计算仅包括登记中心差的奇异值分解和日期算子的正交投影。线性保护不延伸到逐包单位化与其他日期。[结果和开销](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r52/report.md)。

## r53 两类提名交叉确认

[交叉确认入口](../experiments/osr/family_agreement.py)使用 r47 相同的单包特征、地面比较器和前端，无需 r51 的日期包。首次注册传入原 4×139 表，追加传上版状态与当批支持。每个历史前缀独立计算两个候选分布，避免新设备改变先前已作的决定。

```python
from pathlib import Path
from experiments.osr.family_agreement import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r53")
model = Membership.load(root / "osr/state-26.npz")
result = model.verify_one(model.gate.x[0, 0], space=SPACE)
print(result["arm"], result["version"], model.gate.counts)
```

示例仅验证模型重载。实际在线验证依旧输入一条新观测。两类匹配证据均由同一记录产生，重合项只作排序校正。外部接收结果使用 R17B 原提名。[联测与同台错配](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r53/report.md)显示当前仍未达到目标。

## r54 八相位响应

[八相位接口](../experiments/osr/orbit_kernel.py)扩展每条目标观测的表示为 80×320，前 55 块保持 r47 语义，其余容纳两条路径上第一、二次相位谐波的实部和虚部。地面侧仍只需既有模型及 r47 的比较系数。初始化时传入同一匹配表，之后只提供旧模型与当前新增支持。原 r47 的单包特征缺少有序相位响应，不能直接用于该版本。

```python
from pathlib import Path
from experiments.osr import orbit_kernel as gate

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r54")
model = gate.Membership.load(root / "osr/state-26.npz")
print(model.gate.x.shape, model.verify_one(model.gate.x[0, 0], space=gate.SPACE)["arm"])

def verify_packet(reader, bridge, columns, raw, restored):
    # raw、restored 是同一包的两条前端路径，各为 (1, 2, 256)。
    def encoder(iq, recovered):
        native, harmonics = gate.encode(reader, iq, "cuda:0", 1)
        mapped = bridge.transform(native, restored=recovered, old_columns=columns)
        return mapped, native, harmonics
    x = gate.extract(raw, restored, encoder)
    return model.verify_one(x[0], space=gate.SPACE)
```

首个打印用已注册向量检查加载。实际单包函数的 reader、bridge、columns 来自本轮相同的冻结前端，按 [N607 推理路径](../experiments/osr/separate_predict.py) 初始化。相同前端只执行一次相位循环。末轮状态约 13.34 MB。[独立评估](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r54/report.md)中排序与未知拒识下降，不替换此前使用的对照。

## r55 逐模板竞争份额

[匹配风险更新入口](../experiments/osr/template_exposure.py)与 r47 共用 55×320 前端特征和 4×139 系数，不使用相位核或额外的日期包。每次注册时保留当前模板的两组风险校正值、节点数量与准入门槛。任何单独查询均可按当时的模板集合重放，不需要其他查询。状态中每轮 shift_N 的两行分别为等量和加权方式，列按登记顺序。正向修正代表减少扣分，负向代表模板吸引的伪未知高于平均。

```python
from pathlib import Path
from experiments.osr.template_exposure import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r55")
model = Membership.load(root / "osr/state-26.npz")
print(model.gate.counts, model.gate.params["shift_26"].shape)
print(model.verify_one(model.gate.x[0,0], space=SPACE)["arm"])
```

样例用已登记记录检验加载，实际判定使用当前物理包。首批 6 台传入 `params={"table":table}`，后续只传新设备、对应记录 ID、新支持特征与上一版模型。拒识完成后保留外部原提名。末轮状态 9183250 字节，比 r47 多 1962 字节。[独立联测](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r55/report.md)保留使用冻结盲证据的研发耗时和原始单包的实测时延。

## r56 其他模板响应与局部风险

[局部判定入口](../experiments/osr/local_exposure.py)保持 r55 的注册接口。新状态在每阶段保存 profile_N 和 mass_N 两张 N×N 表，分别为星上登记支持的平均响应与留出异机份额。评估候选 j 时，逐参考设备 i 移除 i、j 对应两列，按其余模板响应的 Hellinger 距离确定近邻。过去各版表和门限保留，单包不需要查询队列、类别提名或地面样本。外置身份选择在判定后进行。

```python
from pathlib import Path
from experiments.osr.local_exposure import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r56")
model = Membership.load(root / "osr/state-26.npz")
print(model.gate.counts, model.gate.params["profile_26"].shape)
print(model.verify_one(model.gate.x[0,0], space=SPACE)["arm"])
```

示例使用一条登记支持验证重载。实际部署输入为当前独立物理包，首批注册仍使用冻结 r47 系数，后续仅添加合法支持和上一版状态。26 类状态 9202650 字节。[本轮联测](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r56/report.md)未通过 P0，保留为对照。

## r57 历史模板恢复与旧判定复核

[独立实现](../experiments/osr/reciprocal_review.py)沿用 r55 加权模板分和准入判定。每个前缀存 ref_N、limits_N、budget_N，分别为星上支持交叉响应、保留和恢复门限、经验校准预算与两端越界数。查询按冻结前缀重放，只在当前前向保存各版临时余量。首次登记提供 r47 系数表，增量只传上一状态和新增合法支持。

```python
from pathlib import Path
from experiments.osr.reciprocal_review import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r57")
model = Membership.load(root / "osr/state-26.npz")
print(model.gate.counts, model.gate.params["limits_26"])
print(model.verify_one(model.gate.x[0,0], space=SPACE)["arm"])
```

示例用已登记记录验证加载。实际使用新到达的物理包。26 类状态 9195092 字节。[联测](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r57/report.md)未通过 P0。跨环境使用冻结状态，重估临界次序统计量会受浮点末位差异影响。

## r58 按恢复条件校准

[独立实现](../experiments/osr/conditional_recovery.py)保留原版联合决策作为对照，从星上五条登记支持重放伪未知历史，只用真正等待恢复的伪未知更新上界。wait_N 保存条件门限、样本数、误收预算和观察到的越界数。无符合条件的支持时保留旧上界。门限版本冻结后，两路判定各自重放，不共享查询历史或外部身份。

```python
from pathlib import Path
from experiments.osr.conditional_recovery import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r58")
model = Membership.load(root / "osr/state-26.npz")
print(model.gate.counts, model.gate.params["wait_26"])
print(model.verify_one(model.gate.x[0,0], space=SPACE)["arm"])
```

示例使用登记记录验证加载。实际评测用独立跨日查询，26 类状态 9196214 字节。[联测](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r58/report.md)显示旧设备恢复同时引入大量误收，尚未通过 P0。

## r59 通道相关性复核

[单包与登记入口](../experiments/osr/branch_correlation.py)在冻结 PAMF 的 t1 和 pa_b2 层上只读提取通道相关。使用本版 encode 和 extract 生成独立特征空间，每条记录为 113×320，前 55 行保持 r58 的含义。按原始和 DURA 两路拼入时域、功放、跨分支三张相关表。旧状态沿用原接口，新增输入与当前版本一致时才可扩库。首批注册参数保持 r47 原系数表。

```python
from pathlib import Path
from experiments.osr.branch_correlation import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r59")
model = Membership.load(root / "osr/state-26.npz")
print(model.gate.counts, model.gate.centers.shape)
for arm in ("bilinear_event", "pa_event"):
    print(model.verify_one(model.gate.x[0,0], space=SPACE, arm=arm)["arm"])
```

示例仅检验已登记记录的状态重载。实际查询为独立物理包，内部分数只负责拒识，外部 R17B 在之后提供身份。主版为跨分支，功放版是消融对照。26 类状态 18847446 字节。[联测](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r59/report.md)未通过 P0。

## r60 单次与连续复核

[复核实现](../experiments/osr/witness_persistence.py)使用与 r59 相同的独立前端空间和新的状态版本。各版状态字段 screen_N保存两种证据的门限、登记下尾实际条数和预算。当前复核只检查本版，连续复核在 r59 功放版基础判定连续通过的区间里保留每次检查。每个包独立重放，原始查询在处理后不作为下一包输入。

```python
from pathlib import Path
from experiments.osr.witness_persistence import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r60")
model = Membership.load(root / "osr/state-26.npz")
print(model.gate.params["screen_26"])
print(model.verify_one(model.gate.x[0,0], space=SPACE)["arm"])
```

样例仅用于重载检查。正式使用独立的当前观测。26 类状态 18848640 字节。[本轮联测](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r60/report.md)显示历史复核带来额外误拒，未通过 P0。

## r61 功放整库重构

[整库判定入口](../experiments/osr/gallery_projection.py)与 r59 使用同一个前端空间。每版状态额外保存 gram_N 和 rule_N，分别是拼接两路功放相关中心的 Gram 矩阵，以及各项留出统计的已知均值、伪未知均值、合并方差和证据斜率。程序对当前单包计算四种重构值，按相同版本的校准参数修正动态判定。新增标签只来自本批登记，身份提名始终保持独立。

```python
from pathlib import Path
from experiments.osr.gallery_projection import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r61")
model = Membership.load(root / "osr/state-26.npz")
print(model.gate.params["gram_26"].shape, model.gate.params["rule_26"].shape)
print(model.verify_one(model.gate.x[0,0], space=SPACE)["arm"])
```

重载示例使用登记记录，实际开集联测使用独立跨日观测。[本轮结果](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r61/report.md)附有分日分组比较。

## r62 逐设备功放增量与身份边缘化

[独立实现](../experiments/osr/identity_mixture.py)使用 r59 的时域与功放相关特征空间，逐条计算原加权模板分和功放相似度。每次注册保存 mix_N 两行参数，依次为无条件、条件计算。每行保存回归系数、同机和异机残差均值、合并方差和证据系数。主版在原功放动态余量上加入所有候选的对数加权证据。整条通路在外部身份提名之前完成。

```python
from pathlib import Path
from experiments.osr.identity_mixture import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r62")
model = Membership.load(root / "osr/state-26.npz")
print(model.gate.params["mix_26"])
print(model.verify_one(model.gate.x[0,0], space=SPACE)["arm"])
```

示例仅检查状态加载。联测使用独立当前观测。闭集提名仍由 R17B 提供。[逐项校准与实际结果](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r62/report.md)。

## r63 登记证据方向和强度交叉验证

[实现入口](../experiments/osr/crossed_strength.py)保留 r62 同设备和异设备的登记统计，在应用时计算原方向、条件方向各自的标准化分离度，交换其绝对值。若某方向方差退化或同异机均值相同，其新增证据为零。重放历史与独立单包接口不变，加载时核对状态版本。

```python
from pathlib import Path
from experiments.osr.crossed_strength import Membership, SPACE, exchange

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r63")
model = Membership.load(root / "osr/state-26.npz")
print(exchange(model.gate.params["mix_26"]))
print(model.verify_one(model.gate.x[0,0], space=SPACE)["arm"])
```

示例使用登记特征核对重载。正式联测仍由外部 R17B 提名。末轮状态大小为 18848732 字节。[消融结果](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r63/report.md)未通过 P0。

## r64 跨设备证据强度

[实现入口](../experiments/osr/transfer_strength.py)对登记配对按设备同时留出行列，分别估计功放和三分支联合方向的强度。对 26 类状态，`strength_26` 保存两种方向的分离强度平方统计，`folds_26` 保存各台设备的留出贡献，`coef_26` 保存四个增量方案的系数。参数从星上登记表计算。外部 R17B 保持原提名接口。

```python
from pathlib import Path
from experiments.osr.transfer_strength import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r64")
model = Membership.load(root / "osr/state-26.npz")
print(model.gate.params["strength_26"])
print(model.verify_one(model.gate.x[0,0], space=SPACE)["arm"])
```

示例使用登记特征核对重载。末轮状态为 18852204 字节。[本轮结果](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/report.md)未通过 P0。评分后的真实候选移除分析独立于部署接口。

## r65 模板响应的一致性

[实现入口](../experiments/osr/cohort_agreement.py)调用 r62 相同的星上支持统计。每次扩库更新 `mix_n`，其中 n 为当前类别数。求和分数可以拆成模板整体水平与对应关系，主版进一步同时删除两列分数中的同一首选设备，重新归一其余项。遇到并列时取各次单独删除后的平均值。正式接口只需要单包和已注册状态，不读取其他查询。

```python
from pathlib import Path
from experiments.osr.cohort_agreement import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r65")
model = Membership.load(root / "osr/state-26.npz")
print(model.gate.params["mix_26"].shape)
print(model.verify_one(model.gate.x[0,0], space=SPACE)["arm"])
```

示例使用合法登记特征核对状态重载。对齐分项、跨包替换和独立 R17B 提名详见[本轮报告](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r65/report.md)。借用同一设备其他记录的对照只用于预测冻结后的评分归因。

## r66 异设备模板偏好校正

[实现入口](../experiments/osr/cohort_preference.py)沿用 r62 的 `mix_n` 条件统计。每个前缀增加 `preference_n`，形状为 n×n，行标表示被排除的首选设备，列标表示其他候选的参考概率。矩阵对角为零，每行概率和为 1。更新按当前前缀进行，保留之前的状态。推理使用单包，不依赖其他查询和批量统计。

```python
from pathlib import Path
from experiments.osr.cohort_preference import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r66")
model = Membership.load(root / "osr/state-26.npz")
print(model.gate.params["preference_26"].shape)
print(model.verify_one(model.gate.x[0,0], space=SPACE)["arm"])
```

示例以登记特征核对状态重载。估计只使用星上注册时每台 5 条合法支持，真值侧的偏好迁移分析仅作诊断。[本轮对照与成本](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r66/report.md)。

## r67 登记位移与逐包解析对照

[独立接口](../experiments/osr/cohort_offset.py)保留 r62 的合法登记统计。每个前缀 `offset_n` 保存 n 个按台估计的位移。主版用均值抵消该前缀的公共偏移，独立解析对照按单包其余候选直接计算。前端、5-shot 支持、R17B 提名与 r66 保持相同。

```python
from pathlib import Path
from experiments.osr.cohort_offset import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r67")
model = Membership.load(root / "osr/state-26.npz")
print(model.gate.params["offset_26"].mean())
print(model.verify_one(model.gate.x[0,0], space=SPACE)["arm"])
```

示例使用登记样本检查加载，正式推理不依赖其他记录。已知与未知的顺序下界只在冻结后的评分侧计算。[本轮报告](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r67/report.md)。

## r68 五条注册记录对当前候选的影响

[实现入口](../experiments/osr/support_influence.py)以 r65 的动态判定为基准。逐个候选删去自身五条支持中的一条，其他参考和当前校准保持冻结。模型从已有的星上状态构造留一计算所需的中间量。在线入口使用一条新观测的原始和恢复路径特征，无跨查询状态。

```python
from pathlib import Path
from experiments.osr.support_influence import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r68")
model = Membership.load(root / "osr/state-26.npz")
q = model.gate.x[0,0]
print(model.verify_one(q, space=SPACE)["arm"])
print(model.gate.deletions(q[None,:55]).shape)
```

示例用登记样本核对接口。第二个输出为 1×26×5 的原匹配分减去删样分，未使用 R17B 提名。正式实验只复用只读盲特征，不需要在设备上保存目标查询库。单包推理与离线复算的成本见[第 68 轮报告](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/report.md)。

## r69 设备共同响应的配对分解

[独立入口](../experiments/osr/pair_interaction.py)把每个注册前缀的五折概率二阶矩保存在 `pair_n`，形状为 2×n×n。前一张表模拟已知设备，后一张表隐藏自身模板模拟未知。两表仅使用当期合法登记支持。单包输入与 r65 相同，矩阵乘法分离单模板效应和非对角交互，实际判定不读取其他查询。

```python
from pathlib import Path
from experiments.osr.pair_interaction import Membership, SPACE

root = Path("E:/type10-7/local_artifacts/20261226-phase2-osr-continual-wisig-s2026092701-r69")
model = Membership.load(root / "osr/state-26.npz")
print(model.gate.params["pair_26"].shape)
print(model.verify_one(model.gate.x[0,0], space=SPACE)["arm"])
```

示例以登记特征核对加载。冻结后的同掩码、真实未知与分组比较只用于评分。[第 69 轮报告](../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r69/report.md)。

## R129　补偿窗逐名判定与两文件加载

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r129/report.md)。R129 是独立试验版，尚未通过 P0。此入口只配对同一 F0、同一窗口和同一注册顺序的 R127 登记库。接收和恢复共用单条已对齐的 practical 观测。R88 保持 S0Q0 独立提名。部署只使用登记状态，从当前登记文件恢复较早的规则。源样本、源特征、查询缓存和 R128 对照参数均不需要。

在本分支提交 `6b1334acc8` 或含此实现的后续工作树中导入 [加载器](../experiments/osr/sequence_snapshot.py) 与 [注册验证接口](../experiments/osr/aligned_sequence.py)。示例在 N607 项目根下使用。两文件必须对应同一轮。改成 6、11、16 时，读取该阶段的实际文件。

```python
from pathlib import Path
from experiments.osr import aligned_plane
from experiments.osr.sequence_snapshot import load_snapshot

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r129" / "osr"
n = 26
model = load_snapshot(rules / f"state-{n}.npz", parent / f"state-{n}.npz")

def reject_or_accept(feature, r88_name):
    return model.verify_claim(feature, r88_name, space=aligned_plane.SPACE)
```

这里的 feature 是一条 R127 对齐前端的 161×320 特征。原始接收和 DURA 分支只取同一物理记录，按 R127 的 extract 调用生成特征，不重复移动窗口。r88_name 必须取自当前已登记名单。返回 candidate、margin、accepted、output，分数低于零时 output 为空。各身份从自己的登记阶段起核验历史，始终保留同名最低分。提名切换时该保证不延伸到新名称。

**登记更新。** 既有库先通过上文方式加载。仅用本批合法支持建新前缀。每台恰好 5 个物理 ID，新增特征按新增设备顺序组织为 (新增数, 5, 161, 320)。旧状态和新输出都保留，输出文件名应为未使用路径。下面的函数不读取查询。

```python
def register_batch(model, names, ids, features, new_bank, new_rules):
    old = model.stages[-1][0]
    bank = aligned_plane.Membership.register(
        names, ids, features, previous=old, space=aligned_plane.SPACE
    )
    model.register(bank)
    bank.save(new_bank)
    model.save(new_rules)
    return model
```

当前实验第一批使用已核实 R127 状态。更换特征空间时要按相应输入重新登记，避免混用旧参数。26 台两个文件共 26865864 字节，仅计拒识器状态。加载后支持共享内存，前缀核计算仍存在。

## R130　恢复前后双路的逐包不确定性

[完整报告](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r130/report.md)提供 15 臂的开发结果。沿用 R129 条目的相同 R127 注册状态与原生 161×320 特征，新增[低秩匹配模块](../experiments/osr/aligned_uncertainty.py)。主版未达到 P0，保留为研究对照。每轮只读该时点的两个状态文件。以下代码在包含 R130 实现的工作树导入，状态路径为 N607 现有目录。

```python
from pathlib import Path
from experiments.osr import aligned_plane
from experiments.osr.aligned_uncertainty import Bank

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
bank_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rule_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r130" / "osr"

def load_stage(n):
    return Bank.load(rule_dir / f"state-{n}.npz", bank_dir / f"state-{n}.npz")

def verify(model, feature, candidate):
    return model.verify_claim(feature, candidate, space=aligned_plane.SPACE)
```

更新沿用上述 register_batch，向已有 Bank 追加完整的下一轮登记库，再分别保存登记库和规则。Bank.register 返回当前支持的留包检索和残差有效维数，供登记诊断。只读取场景已补偿的双路 PAMF 坐标。每条查询独立计算，不使用真实标签、日期、信道标识或其他查询。末轮两文件共 26866516 字节，不含前向权重或分类器。全名决策锁定仅约束同一名字从注册以来的最低分，换名后会引入新的放行机会。

## R131　支持设备交叉验证与有向混淆校正

[实验记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r131/report.md) · [实现](../experiments/osr/aligned_attraction.py)。使用 R127 同一登记前缀和 R131 对应文件，不读取历史查询。每个名字的偏差由不同设备对它的响应估计。逐包只在该候选以外的名字上分配权重，从预先拟合的交叉响应矩阵中估计其偏差。候选名由外部 R88 给出。

```python
from pathlib import Path
from experiments.osr import aligned_plane
from experiments.osr.aligned_attraction import Bank

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
prior_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r131" / "osr"

def load_attraction(n):
    return Bank.load(prior_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_attraction(model, feature, r88_name):
    return model.verify_claim(feature, r88_name, space=aligned_plane.SPACE)
```

沿用 R129 的 register_batch 追加合法支持。每轮按当前可用设备重估矩阵，历史参数只影响当时已注册的名字。末轮的两个文件共 26877384 字节，单独拒识规则 30732 字节。N607 全部四轮模型重载、首尾设备验证通过。当前只作研究对照，未通过 P0。

## R132　同一接收记录的三段频谱和独立验证

[研究证据](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r132/report.md) · [接口实现](../experiments/osr/aligned_projective.py)。R132 在 R127 的单条特征之外，还读取本条已对齐 practical 观测和同一 DURA 输出的双路频谱。一次恢复可以同时供两部分使用。不上行地面 IQ 和源特征，不使用仿真真值、时间标签或其他查询。不改 R88 提名。实验尚未达到 P0。

```python
from pathlib import Path
from experiments.osr import aligned_plane
from experiments.osr.aligned_projective import Bank, paired

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
field_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r132" / "osr"

def load_fields(n):
    return Bank.load(field_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_fields(model, feature, raw, restored, candidate):
    return model.verify_claim(feature, paired(raw, restored)[0], candidate,
                              space=aligned_plane.SPACE)

def add_fields(model, names, ids, features, raw, restored, new_parent, new_rules):
    older = model.stages[-1][0]
    bank = aligned_plane.Membership.register(names, ids, features, previous=older,
                                              space=aligned_plane.SPACE)
    model.register(bank, paired(raw, restored), ids)
    bank.save(new_parent)
    model.save(new_rules)
    return model
```

单条 raw 和 restored 均为 (1,2,256)，feature 为同一记录的 R127 描述符 (161,320)。登记时新增 m 台设备、每台 5 条，features 为 (m,5,161,320)，两路信号均按同一设备顺序排成 (5m,2,256)，ids 按相同顺序给出。只保存对应前缀的登记支持、双路频谱和规则。末轮两文件共 27190810 字节。

## R133　独立 OSR 的三段时间差分

[运行与结果](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r133/report.md) · [新版本](../experiments/osr/aligned_bands.py)。保持冻结的 R127 观测描述符、DURA 和 R88 提名。R133 与 R132 的规则文件各自独立，按版本和登记前缀加载。R133 仍为研发版本。

```python
from pathlib import Path
from experiments.osr.aligned_bands import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rule_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r133" / "osr"

def load_contrast(n):
    return Bank.load(rule_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_contrast(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

使用与 R132 相同的 add_fields 入口追加每台 5 条合法支持。单包部署只执行当前候选从登记时起各次已冻结的正交差分验证，20 组等数邻频仅为并行实验对照。末轮拒识状态共 27192202 字节。上游模型发生改变时，按新特征空间重新登记和独立验证。

## R134　同包条件回归验证

[实验报告](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r134/report.md) · [核回归实现](../experiments/osr/aligned_conditional.py)。采用 R127 已发布六核及同一条观测的双路 3×52 复数频谱。当前候选只提供自己的中心，两个回归斜率来自其余登记设备。每轮以实际登记支持拟合，不使用查询来更新核、均值、背景或门限。此为已曝光开发面板研究版本。

```python
from pathlib import Path
from experiments.osr.aligned_conditional import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rule_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r134" / "osr"

def load_conditional(n):
    return Bank.load(rule_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_conditional(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

复用 R132 的 add_fields 接口追加同名、同物理顺序的每台 5 条支持，按新路径保存两个文件。单条输入只取同一个物理记录。登记状态重载时由支持重建所有当前与历史回归斜率，verify_claim 对某个外部候选只检查其已经登记的前缀。26 台时两文件合计 27190806 字节，全前缀的双精度回归斜率另外占用 27878400 字节内存，未含前向网络与缓存。

## R135　有残差尺度约束的独立验证器

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r135/report.md) · [实现](../experiments/osr/aligned_envelope.py)。沿用 R134 的两个预测模型，每次注册按当前支持重新计算总误差界。锁定版仅核验外部候选对应的历次状态。单条接口使用同一个已经对齐的接收记录及其恢复结果，不加载历史查询。R135 作为负结果保留，未替换 R134。

```python
from pathlib import Path
from experiments.osr.aligned_envelope import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r135" / "osr"

def load_envelope(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_envelope(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27191062 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R136　按频段估计方向可靠度的验证器

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r136/report.md) · [实现](../experiments/osr/aligned_directional.py)。R134 双路预测保持，按当期登记支持重新估计 16 组 κ。单条只接收同一观测的对齐双路及对应冻结特征，沿外部提名自登记起的前缀逐一验证，判据为最小边界非负。R134 保留为研究参照。

```python
from pathlib import Path
from experiments.osr.aligned_directional import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r136" / "osr"

def load_directional(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_directional(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27198802 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R137　同一包多个名字的验证器

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r137/report.md) · [实现](../experiments/osr/aligned_cohort.py)。批量和单包均先求本条观测的所有登记名字响应。模型加载时从每个登记前缀的支持重建中心与回归系数，推理只核验外部提名，前缀最低边界非负时接受。异名校正没有满足预设改善要求，保留 R134 为研究参照。

```python
from pathlib import Path
from experiments.osr.aligned_cohort import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r137" / "osr"

def load_cohort(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_cohort(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27191038 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R138　整机留出双变量似然验证器

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r138/report.md) · [实现](../experiments/osr/aligned_bivariate.py)。登记时只读当前 5 条支持，内部留整机和留位置。状态保存两类均值、正则协方差与支持标定统计。使用与 R137 相同的两维证据，逐阶段重建共同波动系数并验证外部名字，历次最低边界非负时接受。R134 保留为参照。

```python
from pathlib import Path
from experiments.osr.aligned_bivariate import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r138" / "osr"

def load_bivariate(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_bivariate(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27191474 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R139　提名概率与三类条件分布

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r139/report.md) · [实现](../experiments/osr/aligned_selection.py)。登记期模拟一台未知，计算候选代理概率。H、M、U 分别对应库内正确、库内错名及库外。状态保存三种提名分布的高斯参数、校准工作点及历史状态，单包只判断外部提名。R134 保留为参照。

```python
from pathlib import Path
from experiments.osr.aligned_selection import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r139" / "osr"

def load_selection(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_selection(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27195590 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R140　局部读出与线性验证

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r140/report.md) · [实现](../experiments/osr/aligned_readout.py)。用登记支持模拟候选，保存按选择概率加权的统计与线性方向。单条核验以原始路 C8 的局部类内距离、核岭响应及同包条件比等为输入，只验证外部指定身份。恢复路仍参与原有同包条件比，额外的恢复路局部读出用于对照。R134 保留为参照。

```python
from pathlib import Path
from experiments.osr.aligned_readout import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r140" / "osr"

def load_readout(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_readout(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27198706 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R141　同包换库校准的备选身份确认

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r141/report.md) · [实现](../experiments/osr/aligned_alternate.py)。除当前候选外，其他身份由原始和恢复路局部核岭分数共同加权，频谱条件比提供确认。每个前缀将备选确认和 R134 局部边界取较高者，再取同名历次最低值。只放行或拒绝指定提名，不更改输出身份。新状态保留用于研究，未替换 R134。

```python
from pathlib import Path
from experiments.osr.aligned_alternate import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r141" / "osr"

def load_alternate(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_alternate(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27191242 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R142　其他名字平均条件比

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r142/report.md) · [实现](../experiments/osr/aligned_aggregate.py)。局部特征投票只用于支持校准，单包直接使用 R134 的全部条件比，去除外部名字后计算其他名字平均证据，与 R134 当期边界取大。自加入起各前缀的最小值非负即接受。该版作为排序研究结果，未替换 R134 的工作点。

```python
from pathlib import Path
from experiments.osr.aligned_aggregate import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r142" / "osr"

def load_aggregate(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_aggregate(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27191422 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R143　按单包前导质量调整身份验证

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r143/report.md) · [实现](../experiments/osr/aligned_difficulty.py)。登记状态保存机内质量回归系数及校准量。单条使用已对齐接收和恢复的频谱，调整 R134 提名边界与 R142 备选均值，再对历次前缀逐名取最小。外部提名保持。R134、R142 分别保留工作点和备选研究参照。

```python
from pathlib import Path
from experiments.osr.aligned_difficulty import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r143" / "osr"

def load_difficulty(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_difficulty(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27193718 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R144　同一包的质量与证据交互

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r144/report.md) · [实现](../experiments/osr/aligned_reliability.py)。拒识器保存每阶段的支持质量尺度及成对估计的交互系数，使用当前包的提名条件比与其余名字均值，叠加原方向边界并取历次最小值。质量匹配仅在独立评分之后计算，部署不读其他查询。保留 R134 和 R142 作原参照。

```python
from pathlib import Path
from experiments.osr.aligned_reliability import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r144" / "osr"

def load_reliability(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_reliability(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27199090 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R145　复投影方向的观测可靠度

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r145/report.md) · [实现](../experiments/osr/aligned_precision.py)。单条估计非活动频点的方向衰减，与注册支持的平均估计相乘。对本名与背景误差用同一组权重，重新计算条件比并叠加原方向边界，再按提名取历史最低值。R134 和 R142 继续作参照。

```python
from pathlib import Path
from experiments.osr.aligned_precision import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r145" / "osr"

def load_precision(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_precision(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27192498 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R146　逐候选排除的散度验证

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r146/report.md) · [实现](../experiments/osr/aligned_tangent.py)。加载登记支持时按每个候选独立重建其余设备上的方向与散度。将本名与背景的三维投影误差应用同一个正半定度量，并用 R134 形式链接到原方向边界。单条核验保留同名各轮最低分。R134 和 R142 继续作为原参照。

```python
from pathlib import Path
from experiments.osr.aligned_tangent import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r146" / "osr"

def load_tangent(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_tangent(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27192746 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R147　按同一名字的公共轴变化更新边界

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r147/report.md) · [实现](../experiments/osr/aligned_axis_update.py)。每次换库只用当前和以前的登记支持重建轴。验证单条观测时，用共同门限和当期预测器比较新旧方向，先按旧轴和历史最低边界收紧，再加回换轴差。初次登记直接用当期分数。原 R134 与 R146 历史切向继续作参照。

```python
from pathlib import Path
from experiments.osr.aligned_axis_update import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r147" / "osr"

def load_axis_update(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_axis_update(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27192486 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R148　按已登记设备数平滑分数更新

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r148/report.md) · [实现](../experiments/osr/aligned_components.py)。对当前包沿各次登记状态计算固定名字的分数变化。直接采用自身、竞争者、回归与方向变化，按登记量平滑基础分、权重、截距和频谱标定。返回各次平滑结果中的最小值，零为接收点。离线回放使用 R127 和 R147 冻结盲表，部署仅用两个当前状态文件及本条输入。

```python
from pathlib import Path
from experiments.osr.aligned_components import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r148" / "osr"

def load_components(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_components(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27192542 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R149　同机与异机的频谱预测

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r149/report.md) · [实现](../experiments/osr/aligned_random_effects.py)。逐候选、逐频点使用原始与 DURA 恢复场的成对三维坐标，计算同机和不同机的对数预测密度差。用同一支持库五折校准并与原平面分数相加，按每个候选自其注册起取历史最小值。模型只返回接收或拒绝该名字。

```python
from pathlib import Path
from experiments.osr.aligned_random_effects import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r149" / "osr"

def load_random_effects(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_random_effects(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27192754 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R150　消去观测长度的方向似然

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r150/report.md) · [实现](../experiments/osr/aligned_angular.py)。原始与恢复两路共 240 维的高斯预测分布沿射线积分，形成方向对数似然比。只用登记支持估计参数和各期阈值。从每个候选首次注册起验证其历史最小边界，保留 R88 已提名的名字或拒绝。

```python
from pathlib import Path
from experiments.osr.aligned_angular import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r150" / "osr"

def load_angular(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_angular(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27193182 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R151　整机留出与候选分数偏差

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r151/report.md) · [实现](../experiments/osr/aligned_offsets.py)。用其他登记设备模拟未注册身份，估计每个候选对不同设备的分数偏差。从 R150 的方向分数减去可靠度收缩后的候选偏差，叠加原平面后取该名字自初次注册以来的历史最小值。R150 的盲表只用于复现实验，部署仅需当前的两个文件。

```python
from pathlib import Path
from experiments.osr.aligned_offsets import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r151" / "osr"

def load_offsets(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_offsets(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27203406 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R152　冒名者条件排名

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r152/report.md) · [实现](../experiments/osr/aligned_rank.py)。每次扩库重算各候选的偏差与名次校正。单条验证按同一包六路相似度排名扣除偏移，平面分数和方向证据相加，按候选从加入起取历史最小值。部署只用同一前缀的两个文件。

```python
from pathlib import Path
from experiments.osr.aligned_rank import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r152" / "osr"

def load_rank(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_rank(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27206274 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R153　全库成员证据

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r153/report.md) · [实现](../experiments/osr/aligned_membership.py)。先对 R88 的同一候选验证从加入至当前的切向分数，再用最新前缀全部身份的排名混合证据判断是否补充接收。候选身份保持原样。该接口为事前主版 current_pool，等权历史对照的结果仅用于分析。

```python
from pathlib import Path
from experiments.osr.aligned_membership import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r153" / "osr"

def load_membership(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_membership(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27195730 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R154　困难配对的补充接收

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r154/report.md) · [实现](../experiments/osr/aligned_hard_pairs.py)。从当前和历次支持库计算全名切向均值、集中度、首名相对分与条件差，逐次同原方向平面及切向判决取大，最后取候选自登记以来的最小值。只验证 R88 的提名。

```python
from pathlib import Path
from experiments.osr.aligned_hard_pairs import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r154" / "osr"

def load_hard_pairs(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_hard_pairs(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27197546 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R155　单调成员分数的逐名验证

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r155/report.md) · [实现](../experiments/osr/aligned_monotone.py)。部署入口对应主版 locked_monotone。登记状态中记录了八项非负权重。用各期自己的观测分数与六路名次验证成员证据，保留原候选。同一包可在不同注册前缀由不同证据达到接收条件。

```python
from pathlib import Path
from experiments.osr.aligned_monotone import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r155" / "osr"

def load_monotone(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_monotone(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)
```

增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27199522 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R156　固定通道的逐名补充判定

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r156/report.md) · [实现](../experiments/osr/aligned_influence.py)。主版 locked_clipped 对每轮的全库与去首名证据取小，再同原切向验证取大，沿名字登记历史取最小值。可用 arm 选择事前对照。部署用同阶段 R127 与本轮两个状态文件。

```python
from pathlib import Path
from experiments.osr.aligned_influence import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r156" / "osr"

def load_influence(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_influence(model, feature, raw, restored, name, arm='locked_clipped'):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE, arm=arm)
```

主版及 locked_all_views、locked_nonleading、locked_drop_tangent、locked_drop_claim 均完成四轮首尾身份单包检查。增量更新仍使用 R132 的 add_fields 入口、当前前缀和每个新增设备 5 条支持，另外保存新一轮的两个文件。末轮合计 27195782 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R157　起始段的单包幅相验证

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r157/report.md) · [实现](../experiments/osr/aligned_ramp.py)。R157 仅作为独立实验版本，主线讲解参照 R156。与 R156 共用 R127 特征接口，另将同一包原始及 DURA 两路的起始等效增益计入候选分数。[流程与示例](osr_flow/index.html)。

```python
from pathlib import Path
from experiments.osr.aligned_ramp import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r157" / "osr"

def load_ramp(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_ramp(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)

def add_ramp(model, r127_bank, new_raw, new_restored, added_ids):
    return model.register(r127_bank, paired(new_raw, new_restored), added_ids)
```

增量时先用每台新增设备的 5 条支持更新 R127，在相同 ID 顺序下调用上面的 add_ramp，并分别保存新一轮两个状态文件。R157 的 paired 含新增观测量，须使用本版入口。末轮合计 27405128 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R158　多包共享的起始证据

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r158/report.md) · [实现](../experiments/osr/aligned_forward.py)。在独立登记支持上估计起始扰动的共享方差和每个包的响应。默认 locked_joint 计算同一候选与新包在共享或不同潜变量下的预测似然比，沿用 R156 成员和历史判定。

```python
from pathlib import Path
from experiments.osr.aligned_forward import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r158" / "osr"

def load_forward(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_forward(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)

def add_forward(model, r127_bank, new_raw, new_restored, added_ids):
    return model.register(r127_bank, paired(new_raw, new_restored), added_ids)
```

增量时先用每台新增设备的 5 条支持更新 R127，在相同 ID 顺序下调用上面的 add_forward，并分别保存新一轮两个状态文件。R158 的 paired 含新增观测量，须使用本版入口。末轮合计 27447156 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R159　共享残差强度的独立接口

[研究记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r159/report.md) · [实现](../experiments/osr/aligned_factorized.py)。默认 locked_profile 在每一已登记前缀缓存原始与恢复路的支持统计量，仅为当次提名计算共享非负增益项。此缓存由支持重建，四期共 59328 字节。

```python
from pathlib import Path
from experiments.osr.aligned_factorized import Bank, paired, parent

runs = Path("/home/szu2070436088/2510044040/CV-SincNet/runs")
parent_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r127" / "osr"
rules_dir = runs / "20261229-phase2-osr-aligned-wisig-s2026092701-r159" / "osr"

def load_factorized(n):
    return Bank.load(rules_dir / f"state-{n}.npz", parent_dir / f"state-{n}.npz")

def verify_factorized(model, feature, raw, restored, name):
    return model.verify_claim(feature, paired(raw, restored)[0], name, space=parent.SPACE)

def add_factorized(model, r127_bank, new_raw, new_restored, added_ids):
    return model.register(r127_bank, paired(new_raw, new_restored), added_ids)
```

增量时先用每台新增设备的 5 条支持更新 R127，在相同 ID 顺序下调用上面的 add_factorized，并分别保存新一轮两个状态文件。R159 的 paired 含新增观测量，须使用本版入口。末轮合计 27447212 字节，未计加载后重建的核回归矩阵及前向模型。四个前缀的真实状态均已通过首尾身份单包验证。

## R160　PAGR-Net PGT2-E 独立拒识入口

[本次联测](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r160/report.md) · [恢复器与注册实现](../experiments/osr/aligned_pagr.py) · [当前配置](../configs/osr_aligned_160.json)

同一份接收记录的原始路和 PGT2-E 恢复路进入 OSR。R88 继续走原始路。复用原 PAMF E50、R42 的两套 C8 投影和 R47 聚合表。不得向本接口传入旧 DURA 支持、特征或判据。PGT2-E 的读出设置有历史开发面板选择记录，只用于当前已曝光的配对诊断。运行环境为 N607 的 CVS-RFFI，工作目录为发布目录 `releases/20261229-phase2-osr-aligned-wisig-s2026092701-r160-release`，设置 `PYTHONPATH=.:code`。下例在四阶段冻结后接收单个 S0Q0 提名。

```python
from experiments.osr.aligned_pagr import Bank, INPUT, frontend
from experiments.pamf_phase2_practical.scalr_pilot import runtime

cfg, rt, root = runtime("configs/osr_aligned_160.json")
extract, _ = frontend(cfg, rt)
folder = root / "osr"

def load_pagr(n):
    return Bank.load(folder / f"state-{n}.npz", folder / f"plane-{n}.npz")

def verify_pagr(model, received, candidate):
    feature, fields = extract(received)
    return model.verify_claim(feature[0], fields[0], candidate, space=INPUT)

def extend_pagr(model, received, names, ids, state_path, plane_path):
    feature, fields = extract(received)
    model.register(feature, fields, names, ids, space=INPUT)
    model.save_pair(state_path, plane_path)
```

输入为已对齐的 float32 数组。单包形状是 (1,2,256)。增量时每个新名字连续 5 条，补充实际物理 ID，两个输出均用新文件。自空库开始时用 Bank() 和本版 basis(root,cfg) 作为首次 register 的 params 参数。恢复器文件为 `runs/20261228-phase1-wisig-crop24-cde-m3-r01/wisig/PGT2/final.pt`。主规则 locked_clipped，固定起始段对照 locked_joint 与 locked_profile。末轮两个状态文件合计 27446252 字节。逐期首尾两名四规则共 32 次单包验证通过。

<a id="osr-portable"></a>

## R161　可替换恢复器的通用拒识接口

[核心函数](../experiments/osr/anchor_verifier.py) · [两种既有前端的适配示例](../experiments/osr/aligned_anchors.py) · [试验结果](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r161/report.md)

恢复器是上游组件。下一次更换时，使用相同的接收窗口、同一批带身份登记记录和新版本的冻结前端，重新生成对应特征与登记状态，沿用相同的判别公式。禁止混用不同时期前端的特征坐标。前端版本来自实际特征提供者，登记版本来自已保存状态。两个版本只用于一致性检查。当前默认工作点仍沿用 locked_clipped。

```python
from experiments.osr import anchor_verifier as osr

def decide(names, sizes, candidate, frames, bank_version, feature_version):
    return osr.baseline(names, sizes, candidate, frames,
                        registered_space=bank_version, space=feature_version)
```

names 为按登记顺序追加的名字，sizes 为各期累计数量。frames 按前缀次序排列，全都针对同一条当前查询。尚未登记该候选的阶段传 None。其余每期传三元组 (None, claim, rescue)。claim 与 rescue 均为该期长度 n 的数组。claim 是已有候选检验的有符号分数 tangent_link，rescue 为执行 tanh 之前的成员证据 clipped。接收条件为从该名字注册起每一期 max(claim[j], tanh(rescue[j]/2)) 均非负。返回候选、最小余量、是否接收和实际输出。这个函数无需额外拟合或加载任何恢复器。上游仍须提供匹配的证据，仅输入任意恢复 IQ 无法直接判定。

R161 的锚点规则仅为研究对照。使用 osr.Bank()，每个前缀调用 register(K,names,ids,space=version)。K 为该期合法支持的六个核矩阵，形状 (6,5n,5n)，连续五条对应一台发射机。save(file) 和 osr.Bank.load(file,names,ids,sizes,space=version) 保存与恢复状态。调用 verify 时三元组首项改为 (6,n) 的偏相关响应，可显式给 arm=osr.BASELINE 或 arm=osr.PRIMARY。前者为保留的基线，后者为这次研究分支。批量盲表和实时单包共用相同数学判据。新前端只需按这个约定形成证据，不需要提供 PAGR 的中间变量或专属网络结构。

N607 数据目录 runs/20261229-phase2-osr-aligned-wisig-s2026092701-r161/osr，当前前端 state-{n}.npz，历史侧 dura-state-{n}.npz。分别配 R160 的 state 与 plane 文件、R159 的 state 与 R127 的 state 文件。末轮新增文件 72822 字节。支持与观测版本不符直接报错。两套实际前端的历史基线复算总计 203904 项，原分数和判决逐项一致。此核对仅验证计算一致性。尚缺第三个实际前端以及独立未曝光面板的泛化证据。

## R162　跨前端的条件置换研究接口

[判据](../experiments/osr/assignment_verifier.py) · [前端接入](../experiments/osr/aligned_assignment.py) · [配对实验](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r162/report.md)

沿用 R161 的登记核与 frames 格式，使用 assignment_verifier.Bank 注册和保存。规则版本 osr-assignment-v1，与旧标定状态分开加载。默认实验分支 birth_conditional 仅在新增名字注册时增加条件证据。实际基线仍用 anchor_verifier.baseline。R162 文件位于 N607 的 runs/20261229-phase2-osr-aligned-wisig-s2026092701-r162/osr，当前和历史路径分别为 state-{n}.npz 及 dura-state-{n}.npz。当前侧另需 R160 对应状态，历史侧配 R159 和 R127。两种真实前端首尾两名、四期、四规则共 64 次加载判定通过。

条件分计算只依赖合法支持的核矩阵和当前包的六路响应。两侧各自的支持估计不同，算法和常量完全相同。条件分输入有序，未来更换前端时，支持核与当前响应的六个视图、设备顺序及特征空间版本须一致。

## R163　全候选负例估计与原基线配对

[独立核心](../experiments/osr/nomination_verifier.py) · [前端适配](../experiments/osr/aligned_nomination.py) · [报告](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r163/report.md)

接口沿用 R161 的六路矩阵和版本检查，模型类 nomination_verifier.Bank。将所有未注册模拟负例与其候选逐一配对估计方向，保留最强候选校准工作点。研究分支 birth_uniform 使用同一组参数公式和控制项，实际基线仍是 anchor_verifier.baseline。申明前端版本后，用各自的合法支持重建判据。该方法无需保存每个前缀的精度矩阵，R163 与 R161、R162 状态文件相互隔离。R163 两侧真实前缀单包验证共 64 次通过。

N607 的 runs/20261229-phase2-osr-aligned-wisig-s2026092701-r163/osr 下，当前侧加载 state-{n}.npz 和 R160 的登记状态。历史侧加载 dura-state-{n}.npz 并配 R159、R127。每个恢复器独立生成对应的核与输入。新规则仅存线性参数、名称、登记 ID 和前缀元数据，末轮附加状态 22512 字节。该接口要求六路证据的含义与登记阶段一致，任意新结构的效果需要实测。

## R164　分开搜索与复核备选设备

[核心算法](../experiments/osr/alternative_verifier.py) · [加载与推理](../experiments/osr/aligned_alternative.py) · [报告](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r164/report.md)

沿用 R161 的公共接口，类 alternative_verifier.Bank，状态版本 osr-alternative-v1。birth_guard 为研究工作点，仅缓解 R163 的负项，实际身份不重排。原判据继续用 anchor_verifier.baseline。R164 在 N607 的 runs/20261229-phase2-osr-aligned-wisig-s2026092701-r164/osr 保存各期 state-{n}.npz（当前 PAGR-E）和 dura-state-{n}.npz（历史对照），与 R160、R159/R127 各自配套。两侧均通过首尾两名、四前缀及四判据共 64 次单包验证。末轮附加状态 21236 字节，承接的六路响应各视图顺序固定。

## R165　去提名后的解释量

[核心算法](../experiments/osr/complement_verifier.py) · [统一加载](../experiments/osr/aligned_complement.py) · [实验记录](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r165/report.md)

模型类 complement_verifier.Bank，状态版本 osr-complement-v1，实验分支 birth_span_guard。register 使用每台五条的六路登记核，保存归一化精度向量及缩放后的法方程矩阵。verify 对单个当前包计算去列正则残差，缓解 R163 在新身份刚加入时的负项。两个前端的输入合同、对照和重建流程同 R161。使用 R165 的 osr/state-{n}.npz 配 R160 及 osr/dura-state-{n}.npz 配 R159/R127，每侧四期首尾候选共 64 次调用通过。末轮附加状态 78070 字节。原通用基线保持。

## R166　三状态混合概率

[核心判据](../experiments/osr/three_state_verifier.py) · [实验入口](../experiments/osr/aligned_three_state.py) · [配对诊断](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r166/report.md)

使用 three_state_verifier.Bank，版本 osr-three-state-v1，研究规则 birth_mixture。接口延续 R161，三种提名策略的三组均值与协方差从每个前缀的支持估计。只在全名预测冻结后绑定真实提名。独立模型采用已知、未知各半的比较先验，输出并非已验证的真实先验概率。核心 posterior 的最后一维依次为已知正确、已知错名、未知。首尾两名四规则和两种前端共 64 次单包验证通过。当前侧末轮附加状态 28212 字节。R166 目录下当前侧与历史侧各自加载对应的 state-{n}.npz 或 dura-state-{n}.npz，上游分别配 R160 或 R159/R127。默认通用工作点保持。

## R167　厚尾密度对照

[通用判据](../experiments/osr/predictive_tail_verifier.py) · [实验入口](../experiments/osr/aligned_predictive_tail.py) · [配对诊断](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r167/report.md)

predictive_tail_verifier.Bank 的版本为 osr-predictive-tail-v1。研究规则 birth_student 使用五维登记统计、固定自由度 4、原协方差作尺度，注册和单条验证沿用 R161 接口。独立已知对数比为 student，已知条件下的命中对数比为 student_right。部署判决还依赖成员补充与之前各期约束，使用 verify 返回的 margin 和 accepted。按当前前端使用 R167 的 state-{n}.npz 配 R160，历史对照使用 dura-state-{n}.npz 配 R159/R127。换前端需重建对应状态。8 套登记统计与 R166 一致，64 次单包回放通过。当前末轮新增状态 28228 字节。通用默认保持 locked_clipped。

## R168　候选与其他身份的动态更新

[通用核心](../experiments/osr/renewal_verifier.py) · [联测入口](../experiments/osr/aligned_renewal.py) · [结果](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r168/report.md)

renewal_verifier.Bank 使用版本 osr-gallery-renewal-v1，研究规则 renew_pooled。注册、加载和单条验证沿用 R161 接口。扩库后，当前提名在每个已有该名字的历史版本上都用同一个名字回放，按新增注册数合并。首次出现直接取当前值。当前侧 R168 的 state-{n}.npz 配 R160，历史侧 dura-state-{n}.npz 配 R159/R127，跨空间重建。当前侧末轮附加状态 19812 字节。单包回放 64 次通过。保持默认 locked_clipped。

## R169　同名条件证据和历史重开

[通用核心](../experiments/osr/coupled_verifier.py) · [联测入口](../experiments/osr/aligned_coupled.py) · [结果](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r169/report.md)

coupled_verifier.Bank 的版本为 osr-coupled-nomination-v1，研究规则 select_matched。当前侧 R169 的 state-{n}.npz 配 R160，历史侧 dura-state-{n}.npz 配 R159/R127。R161 注册与单包接口保持，换前端按新空间重建。重开要求当前原成员、条件增量、去提名的新增与旧库相对证据同时非负。首次出现直接使用当期边界。通过 64 次重载验证。末轮当前侧附加状态 20304 字节，保留默认 locked_clipped。

## R170　方向证据与两路重开

[核心](../experiments/osr/projected_verifier.py) · [实验入口](../experiments/osr/aligned_projected.py) · [报告](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r170/report.md)

projected_verifier.Bank 使用 osr-projected-gallery-v1，研究规则 either_radial。当前侧 R170 文件 state-{n}.npz 配 R160，历史对照使用 dura-state-{n}.npz 配 R159/R127。注册与单包接口和 R161 相同，换前端重建。以完整库的提名方向和去提名后新增设备的方向分别判断重开。单包重载 64 次通过。末轮附加文件 19916 字节。默认仍为 locked_clipped。

## R171　支持参考尺度和候选重开

[通用核心](../experiments/osr/scale_prior_verifier.py) · [联测入口](../experiments/osr/aligned_scale_prior.py) · [完整报告](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r171/report.md)

scale_prior_verifier.Bank 版本 osr-scale-prior-v1，研究规则 review_add_conjugate。沿用 R161 注册与单包接口，同一包对全库分数用于估计位置和尺度。当前侧 R171 state-{n}.npz 配 R160，历史侧 dura-state-{n}.npz 配 R159/R127。前端变化需重建状态。附加文件末轮 19892 字节。两侧 64 次重载单包验证通过。当前通用默认仍为 locked_clipped。

## R172　六维响应的条件校验

[核心](../experiments/osr/view_conditional_verifier.py) · [实验入口](../experiments/osr/aligned_view_conditional.py) · [报告](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r172/report.md)

view_conditional_verifier.Bank 版本 osr-view-conditional-v1，研究规则 review_direct_conditional。沿用 R161 注册与单包接口，批量与单条均使用六路响应和支持拟合的条件二次型。当前侧 R172 state-{n}.npz 配 R160，历史侧 dura-state-{n}.npz 配 R159/R127。新空间须重建。末轮附加文件 34024 字节。通过 64 次单包重载回放。仍保留原通用工作点。

## R173　支持匹配的方差比

[核心](../experiments/osr/shot_spread_verifier.py) · [联测入口](../experiments/osr/aligned_shot_spread.py) · [报告](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r173/report.md)

shot_spread_verifier.Bank 版本 osr-replicate-ratio-v1。研究规则 review_direct_paired。先用 bind_support(ref) 绑定同一空间、同一阶段的合法支持，再按 R161 接口注册。用 aligned_shot_spread.load(file,ref) 重载时自动绑定。当前侧 R173 state-{n}.npz 配 R160，历史侧 dura-state-{n}.npz 配 R159/R127。单包使用 aligned_shot_spread.verify，在原有完整特征中取原始接收路径前 16 个视图，与原成员证据及历史共同判决。独立 score_shots 需要同一条或同一批记录的这 16 个视图，顺序和冻结控制表一致。末轮附加文件 20388 字节。换前端须按新版本绑定并重建状态。64 次重载单包回放通过。默认保留 locked_clipped。

## R174　真实到达支持的提名校准

[核心](../experiments/osr/enrollment_selection_verifier.py) · [登记前 R88 接口](../experiments/osr/r88_enrollment.py) · [联测入口](../experiments/osr/aligned_enrollment_selection.py) · [报告](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r174/report.md)

enrollment_selection_verifier.Bank 版本 osr-offline-enrollment-selection-v1。研究规则 review_direct_calibrated。前 6 台登记时 proposals=None，扩库时给 register 增加 proposals，输入为上一期分类器对本批每条合法支持的旧名索引，顺序与支持 ID 完全一致。分类器适配器只交接这一列。现有 R88 通过隔离 CPU 进程加载此前 R126 的旧库，原分类器不更新。先保存上期提名再绑定当前支持，顺序依照 R173 的 bind_support 和 register，校准统计保存在各期状态。加载及单包接口沿用 R173，当前侧 state-{n}.npz 配 R160，历史侧 dura-state-{n}.npz 配 R159/R127。附加文件 22360 字节。更换上游须隔离版本重建，默认保持 locked_clipped。

## R175　逐包条件选择校正

[核心](../experiments/osr/choice_verifier.py) · [旧库提名](../experiments/osr/r88_enrollment.py) · [联测入口](../experiments/osr/aligned_choice.py) · [报告](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r175/report.md)

choice_verifier.Bank 版本 osr-selection-choice-v1，研究主版 review_direct_soft。登记接口沿用 R174。初始六台 proposals=None，后续扩库先让上一期冻结分类器为本批已获准登记的支持提名。按期执行 bind_support(ref) 后调用 register(K, names, ids, space=..., proposals=...)，仅传入顺序吻合的旧名索引。先计算更新前的预测误差，再更新参数和曲率。不得用只读查询更新，或用本期扩库后的新名替代登记前提名。

按版本和注册期绑定相应的支持视图并调用 aligned_choice.load(file, ref)，再用 aligned_choice.verify(bank, ref, feature, fields, name, space=...) 核验冻结分类器提名，保持身份不变。当前侧 state-{n}.npz 配 R160，历史侧 dura-state-{n}.npz 配 R159/R127。PAGR 末轮附加文件为 22888 字节，两侧四期八个附加文件合计 115080 字节。前端替换后按获准支持重建，禁止跨版本拼接。默认仍为 locked_clipped。

## R176　留出待验身份的参考分布

[核心](../experiments/osr/excluded_verifier.py) · [登记前提名](../experiments/osr/r88_enrollment.py) · [联测入口](../experiments/osr/aligned_excluded.py) · [报告](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r176/report.md)

excluded_verifier.Bank 版本 osr-excluded-claim-v1，研究主版 review_direct_out。接口沿用 R175。扩库前取上一期冻结 R88 对本批登记支持的旧名索引，初始六台 proposals=None。按期 bind_support(ref)，再 register(K, names, ids, space=..., proposals=...)。使用已获准的登记支持离线估计双变量与单变量的参考均值。每个待验身份都从本包的参考集合移除，固定选择模型与全库标定量仍来自合法登记支持。

单包入口为 aligned_excluded.load(file, ref) 和 aligned_excluded.verify(bank, ref, feature, fields, name, space=...)。PAGR 用 R160 同期状态与 state-{n}.npz，DURA 用 R159/R127 同期状态与 dura-state-{n}.npz，禁止跨版本复用。末轮 PAGR 附加文件 22976 字节，两侧四期附加文件合计 115496 字节。已验证八套加载和 64 个单包结果。前端更新后按同一规则从合法支持重建，部署默认保持 locked_clipped。

## R177　单胜与不重复支持的双胜

[核心](../experiments/osr/disjoint_verifier.py) · [登记前提名](../experiments/osr/r88_enrollment.py) · [联测入口](../experiments/osr/aligned_disjoint.py) · [报告](../automation_reports/CV-SincNet/20261229-phase2-osr-aligned-wisig-s2026092701-r177/report.md)

disjoint_verifier.Bank 版本 osr-disjoint-votes-v1，研究主版 review_direct_repeat。先用旧 R88 为本批获准登记的支持给出旧名索引，初始六台 proposals=None。按期 bind_support(ref) 和 register(K, names, ids, space=..., proposals=...)。只在登记支持内部进行留身份与四条支持模拟，校准双胜相对单胜和单胜平方的判别增量。实际验证对候选和竞争者各使用五条支持，始终只读当前单包，保留冻结 R88 提名。

单包入口为 aligned_disjoint.load(file, ref) 和 aligned_disjoint.verify(bank, ref, feature, fields, name, space=...)。PAGR 的 state-{n}.npz 与 R160 同期状态配对，DURA 的 dura-state-{n}.npz 与 R159/R127 同期状态配对。切换版本要按合法支持重建。PAGR 末轮附加文件 25088 字节，两侧四期八个附加文件合计 126056 字节。64 次合成单包核验通过。研究版本仅供配对诊断，当前默认仍为 locked_clipped。

## R178　连续多视图条件增量

[核心](../experiments/osr/scatter_verifier.py) · [登记前提名](../experiments/osr/r88_enrollment.py) · [联测入口](../experiments/osr/aligned_scatter.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r178/report.md)

scatter_verifier.Bank 版本 osr-paired-scatter-v1。研究主版 review_direct_pattern。在上一期冻结 R88 上获取本批支持的旧名索引，初始六台 proposals=None。按期调用 bind_support(ref) 和 register(K, names, ids, space=..., proposals=...)，对登记内留出的设备和支持计算两条平均协方差及线性条件增量。单条验证只使用本包、登记状态及冻结提名，按设备的五条支持计算散布矩阵，禁止跨查询估计。

单包入口为 aligned_scatter.load(file, ref) 和 aligned_scatter.verify(bank, ref, feature, fields, name, space=...)。PAGR 的 state-{n}.npz 配 R160，DURA 的 dura-state-{n}.npz 配 R159/R127，按相同期次和版本加载。切换版本要按合法支持重建。PAGR 末轮附加文件 39872 字节，两侧四期八个附加文件合计 199976 字节。64 次合成单包核验通过。默认仍为 locked_clipped。

## R179　去除提名后的组间与组内差异

[核心](../experiments/osr/repeatability_verifier.py) · [登记前旧名](../experiments/osr/r88_enrollment.py) · [联测入口](../experiments/osr/aligned_repeatability.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r179/report.md)

repeatability_verifier.Bank 版本 osr-rival-repeatability-v1，研究主版 review_direct_member。旧库先为本批支持提名，初始 proposals=None，按期 bind_support(ref) 和 register(K, names, ids, space=..., proposals=...)。拟合时仅用本期合法支持构造错名和留机模拟。单包验证对每个候选排除该设备全部支持，重新计算剩余设备的中心、组间及组内方差。原 R88 提名保持不变。

调用 aligned_repeatability.load(file, ref) 和 aligned_repeatability.verify(bank, ref, feature, fields, name, space=...)。当前侧 state-{n}.npz 与 R160 同期文件配对，历史侧 dura-state-{n}.npz 配 R159/R127。切换版本需以登记支持重建，禁止拼接历史状态。PAGR 末轮附加文件 23572 字节，两侧四期附加文件合计 118536 字节。64 个单包核验通过。研究候选只作诊断，默认保持 locked_clipped。

## R180　保留错名选择概率的标定

[核心](../experiments/osr/error_selection_verifier.py) · [旧名提名](../experiments/osr/r88_enrollment.py) · [联测入口](../experiments/osr/aligned_error_selection.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r180/report.md)

error_selection_verifier.Bank 版本 osr-error-selection-v1，研究主版 review_direct_selected。扩库前使用上一期冻结 R88 给本批支持提名，初始 proposals=None。按期调用 bind_support(ref) 和 register(K, names, ids, space=..., proposals=...)。注册支持内部按设备和记录留出，拟合代理选择逆温度，再按各包可见错名总概率加权，真名列只参与竞争和校准，不作为错名项。查询时没有错名分组或真名输入，仅根据候选逐条计算方差比。

调用 aligned_error_selection.load(file, ref) 和 aligned_error_selection.verify(bank, ref, feature, fields, name, space=...)。PAGR 的 state-{n}.npz 配 R160 对应期次，历史侧 dura-state-{n}.npz 配 R159/R127。切换版本用合法支持重建。PAGR 末轮附加文件 25284 字节，两侧四期附加文件合计 127048 字节，64 次合成单包核对通过。仍为开发诊断，默认锁定 locked_clipped。

## R181　历史与当前分开处理

[规则](../experiments/osr/transient_verifier.py) · [单包与离线联测入口](../experiments/osr/aligned_transient.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r181/report.md)

研究主版 review_direct_snapshot_selected，规则版本 osr-membership-transient-v1。登记权重格式与 R180 的 osr-error-selection-v1 一致，不额外学习模型。按 R180 先在旧库求新支持提名，再以 bind_support 和 register 构建状态。用 aligned_transient.load(file, ref) 及 aligned_transient.verify(bank, ref, feature, fields, name, space=...) 在当前单包上依次算过各期的身份历史和本期两条分数，原提名保持。离线联测的 readout 可直接处理 R180 未绑定的全名表，两条路径已用 64 次合成单包核对。

当前侧 state-{n}.npz 配 R160，历史侧 dura-state-{n}.npz 配 R159/R127，均按期重载。复用仅限 R180 的已冻结同版本及同序列。更换前端后根据合法支持重新建立状态。PAGR 末轮附加文件 25284 字节，八个文件 127048 字节。R181 未晋级。

## R182　预计算单包接口

[实现](../experiments/osr/prepared_osr.py) · [数值对照与计时](../experiments/osr/aligned_prepared.py) · [测试](../tests/test_osr_prepared.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r182/report.md)

默认规则 locked_clipped 只需要冻结的前置登记对象。PAGR 例子中的 folder 指 R160 的 osr 文件夹，n 为 6、11、16、26 之一。feature 和 fields 是同一固定接收记录经对应前端产生的单条输出。name 是当前 R88 提名。一个实例服务于同一版本、同一前缀的任意独立查询，每次扩库或更新上游后重新准备实例。

```python
from pathlib import Path
from experiments.osr import aligned_pagr as front, prepared_osr as fast

folder = Path(folder)
ref = front.Bank.load(folder / f"state-{n}.npz", folder / f"plane-{n}.npz")
gate = fast.Prepared(ref, space=front.INPUT)
decision = gate.verify(feature, fields, name, space=front.INPUT)
```

研究规则 fast.OUT 与 fast.TRANSIENT 另需同时期的 R181 规则状态文件，用 aligned_prepared.load(file, ref, space=front.INPUT, arm=fast.TRANSIENT) 构造。当前状态默认从获准登记支持重建，禁止把实验的查询表、历史真值或评测标签当成部署依赖。更换恢复器时重新形成与当前特征坐标匹配的 ref 和规则状态，保持算法一致。缓存仅含登记变换，不保存查询记录。26 台默认专用数组 32714240 字节，研究版 38309440 字节，未计其他对象。

## R183　单包时钟补充分数

[独立分支](../experiments/osr/oscillator_verifier.py) · [联测](../experiments/osr/aligned_oscillator.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r183/report.md)

oscillator_verifier.Bank，版本 osr-clock-posterior-v1。使用同一记录的原始受扰路径，按期 register(iq, names, ids, space=capsule) 登记本批每台五条支持。按保存的设备名和支持顺序用 Bank.load(file, names, ids, space=capsule) 重载。单包 verify(iq, name, margin, space=capsule, method="extra") 接收独立的 2×256 观测、R88 名字和基础拒识余量。该物理分支按命名候选计算条件对数比，保持提名不变。两端共用观察与物理状态，基础判决分别按上游版本加载。研究主版 locked_clock_extra 仅作已曝光诊断，不替换默认规则。四期状态文件总计 60388 字节。

## R184　已登记设备的载波竞争

[独立分支](../experiments/osr/carrier_verifier.py) · [联测](../experiments/osr/aligned_carrier.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r184/report.md)

carrier_verifier.Bank，版本 osr-carrier-competition-v1。登记、保存、按版本与支持顺序加载同 R183。单包 verify(iq, name, margin, space=capsule, method="bounded") 保留载波冲突，按当前库相对权重缩小载波的正向确认。主版 locked_frequency_bounded 仅作已曝光开发诊断。状态保存已登记观测的时钟估计与协方差，四期文件共 60452 字节。扩库后用当前支持重估噪声和竞争关系。原始受扰分支两端共用，基础余量与上游版本匹配。

## R185　登记前的候选选择校正

[独立分支](../experiments/osr/tilt_verifier.py) · [旧库提名](../experiments/osr/r88_enrollment.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r185/report.md)

tilt_verifier.Bank，版本 osr-carrier-nomination-v1。初始六台 register(iq, names, ids, space=capsule, proposals=None)，后续三期在新设备加入前得到上一版 R88 对本批支持的提名索引，按登记顺序分别传入长度 25、25、50 的整数向量 proposals。保存与加载均绑定已注册支持顺序及版本。单包 verify(iq, name, margin, space=capsule, method="conditional") 只校正给定名字。四期状态共 62804 字节。研究版 locked_tilt_conditional 仅用于已曝光开发诊断。

## R186　去载波与线性趋势的共同波动

[特征与验证器](../experiments/osr/coherence_verifier.py) · [联测](../experiments/osr/aligned_coherence.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r186/report.md)

coherence_verifier.Bank 版本 osr-stf-common-residual-v1。按 R183 的接口登记或重载，每台保留五组 18 维残差摘要与 2 维相对噪声。扩库更新设备内质量回归与预测分布。单条 verify(iq, name, margin, space=capsule, method="phase") 只判给定提名。附加四期状态共 93492 字节。实验主版 locked_coherence_phase 未通过单包区分度判据，保留为研究对照。

## R187　标准激励下的包络响应

[独立分支](../experiments/osr/envelope_memory_verifier.py) · [联测](../experiments/osr/aligned_envelope_memory.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r187/report.md)

envelope_memory_verifier.Bank，版本 osr-short-long-memory-v1。按 R183 接口扩库、保存并按原支持顺序加载。每条登记记录保留 11 个复系数及测量方差，四期文件共 124140 字节。verify(iq, name, margin, space=capsule, method="lag") 只验证给定的 R88 候选。主版 locked_gmp_lag 为研发消融，未晋级。

## R188　测量精度与观测似然积分

[独立分支](../experiments/osr/integral_verifier.py) · [注册与单包核验](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r188/report.md) · [门限上限](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r188/limits.html)

integral_verifier.Bank，版本 osr-memory-integral-v1。按 R183 接口从同一条原始受扰窗口登记和核验，在注册时只用已登记的测量矩阵及摘要拟合方差，四期状态共 463948 字节。verify(iq, name, margin, space=capsule, method="full") 以复数观测似然积分验证给定名字。主版 locked_integral_full 为研发对照，默认单包接口仍用 R182 的 Prepared 和 locked_clipped。tools/osr_rank_limits.py 仅供冻结后的独立评分，输出聚合计数与上限，不保存门限。

## R189　载波条件下的提名选择模型

[独立分支](../experiments/osr/conditional_pool_verifier.py) · [联测](../experiments/osr/aligned_conditional_pool.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r189/report.md)

conditional_pool_verifier.Bank，版本 osr-frozen-selection-physics-v1。沿用 R185 的旧库提名顺序与登记接口。在初始六台缺少历史提名时，主版增量为零。登记后 verify(iq, name, margin, space=capsule, method="selected") 返回给定提名的条件判决，四期附加文件共 178540 字节。两端使用相同物理量及提名，locked_pool_selected 仅为研究对照。

## R190　冻结时域与功放响应双谱

[附加读出](../experiments/osr/bispectrum_verifier.py) · [联测入口](../experiments/osr/aligned_bispectrum.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r190/report.md)

bispectrum_verifier.Bank，版本 osr-c8-bispectrum-pamf-f0-2701-crop24-v1。用 encode(reader, iq, device, batch) 只读同一包冻结 PAMF 两个内部层，得到每条 9×136×4×2 的统计量。用该张量代替 R183 接口里的原始 IQ。按设备名、支持顺序和 capsule 加载。单条 verify(observation, name, margin, space=capsule, method="coupled") 保持原始 R88 候选。四期附加状态共 23176876 字节，含研究对照读数。冻结识别器或读出变化时重建。默认仍为 R182。

## R191　完整相位轨道积分

[模型与枚举](../experiments/osr/phase_integral_verifier.py) · [联测](../experiments/osr/aligned_phase_integral.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r191/report.md)

phase_integral_verifier.Bank，版本 osr-c8-orbit-marginal-f0-2701-v1。由 encode(reader, iq, device, batch) 从同一条受扰包提取 8×976 的冻结读数。register 按五条一组更新轨道模板和相关系数。四期附加状态 20778988 字节，按设备、支持顺序和 capsule 加载。verify(observation, name, margin, space=capsule, method="posterior") 使用 CPU 完整积分，批量核对使用 GPU 分块。候选 locked_haar_posterior 明显增大误收，仅供模型失配研究。

## R192　旋转可交换的协方差与提名校准

[白化与选择模型](../experiments/osr/orbit_covariance_verifier.py) · [联测入口](../experiments/osr/aligned_orbit_covariance.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r192/report.md)

orbit_covariance_verifier.Bank，版本 osr-c8-equivariant-whitening-2701-v1。输入与 R191 相同。新增设备按 R185 的约定先用前一版 R88 获取本批支持的 proposals，注册时传入该整数向量，初期传 None。重载时按保存的版本、支持顺序和选择系数重建原轨道与白化模型。verify(observation, name, margin, space=capsule, method="selected") 保持候选名固定。四期附加状态共 20782572 字节。该分支仍为研究对照。

## R193　匹配旧库与支持条数的校准

[匹配试验](../experiments/osr/matched_trials_verifier.py) · [联测入口](../experiments/osr/aligned_matched_trials.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r193/report.md)

matched_trials_verifier.Bank，版本 osr-c8-matched-trials-v1，登记与加载按 R192 接口。实际 R88 在旧库五条状态上提供新支持的提名，拒识匹配暂留四条，部署恢复为五条。verify(observation, name, margin, space=capsule, method="balanced") 校正既有提名。四期状态 20782700 字节，含 7×2 校准系数。主版仅作研究对照。

## R194　按时间位置建模的协方差核验

[逆 Wishart 模型](../experiments/osr/temporal_spd_verifier.py) · [联测](../experiments/osr/aligned_temporal_spd.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r194/report.md)

temporal_spd_verifier.Bank，版本 osr-c8-temporal-covariance-f0-2701-v1。经 encode 得到 4×34×34 的矩阵，按 R190 方式输入。verify(observation, name, margin, space=capsule, method="joint") 保留 R88 名字。四期附加状态 10968548 字节。对照与主版只作诊断，主版存在严重误收。

## R195　按登记支持估计信道的短长训练核验

[频点观测与似然](../experiments/osr/pilot_ratio_verifier.py) · [联测入口](../experiments/osr/aligned_pilot_ratio.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r195/report.md)

pilot_ratio_verifier.Bank，版本 osr-pilot-response-posterior-v1。沿用 R183 单条受扰 IQ 与给定名字接口，登记每台 5 条，更新非负时延功率、测量精度与设备随机效应。verify(iq, name, margin, space=capsule, method="conditional") 固定 [204,252) 长段和 ±4 点响应。四期附加状态 331932 字节。无源域逐条记录。研究版未替换原默认。

## R196　考虑有限窗口边界的短长段验证

[有限响应](../experiments/osr/finite_field_verifier.py) · [联测](../experiments/osr/aligned_finite_field.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r196/report.md)

finite_field_verifier.Bank，版本 osr-finite-field-contrast-v1。沿用 R195 的星上登记与加载接口，用 20 抽头和 56 点后段进行推理。verify(iq, name, margin, space=capsule, method="full") 保持 R88 提名。支持摘要含 12 个短段频率和 56 个长段复观测及噪声，四期文件共 369644 字节。未替换默认。

## R197　短段到长段的复高斯过程

[高斯过程](../experiments/osr/field_gp_verifier.py) · [联测入口](../experiments/osr/aligned_field_gp.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r197/report.md)

field_gp_verifier.Bank，版本 osr-complex-field-gp-v1。输入同 R196。register 用合法登记支持拟合共享和设备相关协方差，verify(iq, name, margin, space=capsule, method="hierarchy") 比较给定名字与全新设备的预测证据。四期状态共 369564 字节。注册时更新全库模型，无查询状态。研究主版仅作开发诊断。

## R198　复矩阵输出协方差的积分预测

[时间协方差](../experiments/osr/matrix_gp_verifier.py) · [联测入口](../experiments/osr/aligned_matrix_gp.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r198/report.md)

matrix_gp_verifier.Bank，版本 osr-matrix-gp-temporal-v1。按 R197 登记、加载，保留其行核并利用当前支持估算输出协方差。verify(iq, name, margin, space=capsule, method="student") 将候选与新设备的预测对数密度差加到基础分数。四期状态 369596 字节。未替换默认。

## R199　候选对公共预测的有符号贡献

[方向核验](../experiments/osr/innovation_verifier.py) · [联测入口](../experiments/osr/aligned_innovation.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r199/report.md)

innovation_verifier.Bank，版本 osr-field-innovation-contrast-v1。按 R185 记录到达时的旧库提名，按 R198 估算时间协方差。verify(iq, name, margin, space=capsule, method="selected") 使用留一真名和登记前实际提名的等方差 t₄ 对数密度差。初始六台保持原判。四期状态 372076 字节。未替换默认。

## R200　登记支持的多视图同异机密度比

[多视图成员证据](../experiments/osr/relation_verifier.py) · [联测入口](../experiments/osr/aligned_relation.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r200/report.md)

relation_verifier.Bank，版本 osr-pair-relative-c8-f0-2701-crop24-v1。encode(reader, iq, device, batch) 拼接同条接收记录的冻结原生 C8 视图与接收窗口。Bank.register 在每期重新留一拟合 20 项证据的线性与二次配对关系。verify(observation, name, margin, space=capsule, method="member") 对注册库等权取平均似然比，仅决定接收。四期状态合计 6541204 字节。未替换默认。

## R201　按实际登记批次的全库校准

[嵌套支持留出](../experiments/osr/prequential_verifier.py) · [联测入口](../experiments/osr/aligned_prequential.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r201/report.md)

prequential_verifier.Bank，版本 osr-prequential-relation-f0-c8-crop24-v1。沿用 R200 的 encode 与登记输入。verify(observation, name, margin, space=capsule, method="matched") 使用全库平均似然比，按当时可见的整批新增设备和旧库交叉验证数据估计零点与尺度。四期状态合计 6541236 字节，不更换默认。

## R202　固定矩阵上的设备对应

[同机内配对](../experiments/osr/association_verifier.py) · [联测入口](../experiments/osr/aligned_association.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r202/report.md)

association_verifier.Bank，版本 osr-assignment-u-c8-f0-crop24-v1，与 R200 共用 encode。保留登记的 8 组原生 C8 视图、频偏及测量方差。verify(observation, name, margin, space=capsule, method="matched") 按不同物理支持的交叉乘积构造设备对应，并用整机留出作标定。四期状态 6092708 字节。未替换默认。

## R203　同机内部时钟证据与原生特征的对应

[证据分解](../experiments/osr/within_clock_verifier.py) · [登记状态](../experiments/osr/frozen_registration.py) · [联测入口](../experiments/osr/aligned_within_clock.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r203/report.md)

within_clock_verifier.Bank，版本 osr-packet-clock-components-c8-v1。保持 R200 的 encode 接口和 R202 的登记测量，独立版本注册与加载。verify(observation, name, margin, space=capsule, method="alignment") 计算每台发射机内部的共变关系并按重排方差标定。四期状态合计 6092724 字节。未替换默认。

## R204　按首次登记保护附加余量

[逐名前缀保护](../experiments/osr/protected_cohort_verifier.py) · [联测入口](../experiments/osr/aligned_protected_cohort.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r204/report.md)

protected_cohort_verifier.Bank，版本 osr-protected-cohort-c8-v1。沿用 R202 登记及观察接口。verify(observation, name, margin, space=capsule, method="guarded") 要求基础 margin 为同版本单调的 locked_clipped。按名字首次出现到当前的各期分别计算注册证据，使用最小值附加到基础余量。换用允许扩张的基础规则时只保证附加项不增。各期状态只存当时获准的目标支持测量，合计 6092612 字节。加载后按历史前缀重建，无需保留查询。不更换默认。

## R205　按名字固定首次条件贡献

[单名条件分](../experiments/osr/birth_witness_verifier.py) · [联测入口](../experiments/osr/aligned_birth_witness.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r205/report.md)

birth_witness_verifier.Bank，版本 osr-conditional-birth-raw-c8-v1。R200 的 encode，R185 的旧库提名接口。register 新增支持时同时提交旧库在该批的 proposals。verify(observation, name, margin, space=capsule, method="conditional") 使用 R204 的前缀保护基础和该名字首次出现时的条件证据。四期状态共 6095060 字节。未替换默认。

## R206　条件似然的首次登记规则

[条件估计](../experiments/osr/conditional_birth_verifier.py) · [联测入口](../experiments/osr/aligned_conditional_birth.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r206/report.md)

conditional_birth_verifier.Bank，版本 osr-birth-schur-c8-v1，输入与 R205 一致。verify(observation, name, margin, space=capsule, method="schur") 以首次登记时旧库的实际提名估计条件似然，原始六台无单名调整，库级保护沿用 R204。四期状态 6094900 字节，不更换默认。

## R207　用登记期的秩封顶

[嵌套留出和判决](../experiments/osr/rank_gate_verifier.py) · [联测入口](../experiments/osr/aligned_rank_gate.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r207/report.md)

rank_gate_verifier.Bank，版本 osr-rank-cap-f0-c8-v1。沿用 R204 的登记和观测接口。verify(observation, name, margin, space=capsule, method="birth") 使用 R204 原判余量和名字首次登记秩上限的较小者。输入 margin 仍是未附加 R204 调整前的 locked_clipped。四期状态 6092532 字节，加载后重建各折，不更换默认。

## R208　六类头的初始身份核验

[分类头与秩](../experiments/osr/initial_head_verifier.py) · [联测入口](../experiments/osr/aligned_initial_head.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r208/report.md)

initial_head_verifier.Bank，版本 osr-original-head-c8-f0-crop24-v1。encode(reader, iq, device, batch) 在原有原生视图之外同一次提取 8×6 默认头输出。verify(observation, name, margin, space=capsule, method="consensus") 仅对初始六台额外取秩上限。传入的 margin 是 locked_clipped。四期状态共 6206004 字节，不更换默认。

## R209　冻结头的列差投影

[判别子空间](../experiments/osr/old_space_verifier.py) · [联测入口](../experiments/osr/aligned_old_space.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r209/report.md)

old_space_verifier.Bank，版本 osr-old-head-subspace-f0-crop24-v1。encode 在 R208 同次原生观测上补充单位向量探针得到的类间差投影。verify(observation, name, margin, space=capsule, method="ratio") 仅对六个原始名字按判别分量与中心化剩余分量的长度比做低尾软修正。四期状态共 6585916 字节，不更换默认。

## R210　同机波动修正的设备均值散布

[均值噪声估计](../experiments/osr/support_span_verifier.py) · [联测入口](../experiments/osr/aligned_support_span.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r210/report.md)

support_span_verifier.Bank，版本 osr-mean-scatter-old-f0-c8-v1。R200 的 encode 和 R204 的输入余量，verify(observation, name, margin, space=capsule, method="corrected") 只对最初六个名字按修正后散布的正方向做低尾软修正。四期状态共 6092660 字节，不更换默认。

## R211　视图之间的交叉预测

[跨视图核验](../experiments/osr/cross_view_verifier.py) · [联测入口](../experiments/osr/aligned_cross_view.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r211/report.md)

cross_view_verifier.Bank，版本 osr-initial-view-transfer-f0-c8-v1。沿用 R200 的 encode 和 R204 基础。verify(observation, name, margin, space=capsule, method="transfer") 用五组视图在其余组上的身份概率互相验证。仅修正原始名字，新增名字完整保留 R204，四期状态合计 6092740 字节。不更换默认。

## R212　匹配规模的设备留出似然

[等规模子库](../experiments/osr/deletion_likelihood_verifier.py) · [联测入口](../experiments/osr/aligned_deletion_likelihood.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r212/report.md)

deletion_likelihood_verifier.Bank，版本 osr-device-omission-t4-f0-c8-v1。使用 R200 的 encode。verify(observation, name, margin, space=capsule, method="mixture") 按首次登记的每个缺一设备子库分别测量绝对和相对优势，计算名字混合量并叠加 R204 保护。四期状态共 6092692 字节，不更换默认。

## R213　记录登记前的实际误收

[双端登记重放](../experiments/osr/enrollment_errors.py) · [条件证据](../experiments/osr/arrival_errors_verifier.py) · [联测入口](../experiments/osr/aligned_arrival_errors.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r213/report.md)

arrival_errors_verifier.Bank，版本 osr-previous-errors-c8-v1。沿用 R200 的 encode，新增时除 proposals 外传入 prior，即上期基础 locked_clipped 对这批支持实际 R88 提名的余量。由旧库测量重建 R204 增量并标记登记前是否误收。space 为 capsule 与对应前端基础状态标识的拼接，两侧隔离。verify(observation, name, margin, space=space, method="robust") 对两个条件头共同的方向取保守值。PAGR 和 DURA 四期附加状态分别 6098156、6101436 字节。未替换默认。

## R214　同一选择规则下的条件证据

[实现](../experiments/osr/matched_selection_verifier.py) · [联测入口](../experiments/osr/aligned_matched_selection.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r214/report.md)

matched_selection_verifier.Bank，版本 osr-matched-view-conditional-c8-v1。复用 R200 encode 和基础 locked_clipped 余量，按固定顺序登记可用支持。verify(observation, name, margin, space=space, method="conditioned") 按该名字首次登记的标定头计算条件项，外部名字保持 R88 提名。另有 protected 分别取两种证据的前缀最小值。四期共 6092740 字节附加状态，未更换默认。

## R215　配对保护同一次登记的证据

[实现](../experiments/osr/joint_history_verifier.py) · [联测入口](../experiments/osr/aligned_joint_history.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r215/report.md)

joint_history_verifier.Bank，版本 osr-joint-enrollment-history-c8-v1。保存登记支持的 C8 和同包时钟读出，重建 R204 和 R214 历史头。verify(observation, name, margin, space=space, method="paired") 只读名字首次登记以来的实际时期，每期两项先相加再取最小值。基础 margin 对同一包和同一名字若随登记不增，最终余量也不增。重换基础模块要重新核实这个前提。四期附加文件 6092740 字节，未替换默认。

## R216　用旧库控制登记时的相似度

[实现](../experiments/osr/entry_cohort_verifier.py) · [联测入口](../experiments/osr/aligned_entry_cohort.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r216/report.md)

entry_cohort_verifier.Bank，版本 osr-entry-control-c8-v1。保持 R200 encode 和 locked_clipped 输入。verify(observation, name, margin, space=space, method="conditional") 对新名按登记批次计算留出一台其他设备时的平均预测，旧库分数仅作协变量。首次六台该项为零。四期附加状态合计 6092564 字节，未替换默认。

## R217　登记分数的配对敏感度

[实现](../experiments/osr/paired_revision_verifier.py) · [联测入口](../experiments/osr/aligned_paired_revision.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r217/report.md)

paired_revision_verifier.Bank，版本 osr-paired-revision-c8-v1。复用 R215 登记支持与分类系数。verify(observation, name, margin, space=space, method="stable") 以各期删去同序号支持后的分差估计敏感度，允许超过敏感度的证据上升解除部分历史否决。主版允许同名重开，返回的接收名字保持输入提名。四期附加状态共 6092596 字节，未替换默认。

## R218　球面随机方向与注册支持

[实现](../experiments/osr/spherical_identity_verifier.py) · [联测入口](../experiments/osr/aligned_spherical_identity.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r218/report.md)

spherical_identity_verifier.Bank，版本 osr-spherical-identity-c8-v1。verify(observation, name, margin, space=space, method="mixture") 使用 R200 原始路 C8 观测和同包 locked_clipped 基础余量。上游 R88 提供名字，拒识器读取该名字首次登记时的库、条件浓度和一维校准，再加 R215 的联合保护。四期附加状态合计 6092644 字节。未更换默认。

## R219　按各期登记集合重建切向空间

[实现](../experiments/osr/tangent_identity_verifier.py) · [联测入口](../experiments/osr/aligned_tangent_identity.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r219/report.md)

tangent_identity_verifier.Bank，版本 osr-tangent-prediction-c8-v1。verify(observation, name, margin, space=space, method="tangent") 保留 R215 同期保护，在各名首次登记时计算去除公共方向的球面预测。whitened 为对同机变动子空间收缩的对照。四期附加状态 6092644 字节，未替换默认。

<a id="osr-r220"></a>

## R220　共享原始路的单包入口

[独立接口](../experiments/osr/shared_readout_verifier.py) · [顺序登记、重载和联测](../experiments/osr/aligned_shared_readout.py) · [预计算](../experiments/osr/prepared_osr.py) · [实测](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r220/report.md)

**外部输入为单个已对齐的 practical 观测和一项上游提名。** 以 N607 项目目录下的 `releases/20261230-phase2-osr-aligned-wisig-s2026092701-r220-release` 为 CWD，使用 CVS-RFFI 和 `PYTHONPATH=.:code`。当前上游仍为 R88 S0Q0 neighbor。R220 只返回输入的名字或拒绝。下例使用 R215 同期保护研究规则，原 locked_clipped 默认基线独立保留。

```python
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from experiments.osr import aligned_pagr as front
from experiments.osr.shared_readout_verifier import load_pagr

cfg, rt, root = runtime("configs/osr_aligned_220.json")
readout, probe = front.frontend(cfg, rt, share_raw=True)
endpoint = load_pagr(root / "osr", 26, readout, capsule=cfg["capsule"])

def verify_one(received, candidate):
    return endpoint.verify(received, candidate, space=front.INPUT, method="paired")
```

received 为 float32 的 (2,256) 数组，两个通道按 I、Q 排列。输入已统一补偿 24 点，调用方不重复移动窗口。candidate 是当前已登记名字。返回 candidate、accepted、margin 和 output。拒绝时 output 为 None。可用配对方法有 guarded、paired、split、now。每次只应用实参指定的一种。

**注册与状态。** 从 6 台开始，每台 5 条合法支持，依次追加 5、5、10 台。在新批次用一次 readout 形成 f、h、x。基础 Bank.register(f,h,tx,ids,space=front.INPUT,params=...) 只在初次接收 R47 聚合表。附加 joint_history_verifier.Bank.register(x,tx,ids,space=key(capsule,front.INPUT)) 读取同批支持。基础 save_pair 和附加 save 产生三份状态。两边 ID 和名字完全一致后切换至新快照。完整调用参见联测入口。推理不回写登记状态。R220 的在机路径如下。

```text
/home/szu2070436088/2510044040/CV-SincNet/runs/20261230-phase2-osr-aligned-wisig-s2026092701-r220/osr
  base-{6,11,16,26}.npz
  plane-{6,11,16,26}.npz
  state-{6,11,16,26}.npz
```

26 台三文件共 30129922 字节，基础预计算另有 32714240 字节。体积不含上游网络、R88 和其余内存。地面原始 IQ 与地面逐条特征均无参与。测评对照、查询和真值表不属于部署输入。加载的两个状态空间均绑定前端版本。更换恢复器时用相应读出函数、同包三项输出和新空间重建基础与附加登记，构造 Endpoint，沿用同一验证规则。当前 load_pagr 专用于 PGT2-E。R220 仅在已曝光开发面板上做一致性复验。

## R221　去除时钟线性成分的同机内关联

[实现](../experiments/osr/conditional_alignment_verifier.py) · [联测](../experiments/osr/aligned_conditional_alignment.py) · [全程分解](../tools/osr_trajectory_audit.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r221/report.md)

conditional_alignment_verifier.Bank，版本 osr-conditional-alignment-c8-v1。沿用 R200 读出和 locked_clipped 基础余量，verify(observation, name, margin, space=space, method="residual") 对 R215 增加同名登记时固定的十对跨分支条件项。四期附加状态共 6092692 字节，不替换默认。分析程序 explain 模式只用于已固定四期预测的评分侧聚合。

## R222　归一化前的分支长度

[实现](../experiments/osr/orbit_radius_verifier.py) · [联测](../experiments/osr/aligned_orbit_radius.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r222/report.md)

orbit_radius_verifier.Bank，版本 osr-orbit-radius-c8-v1。通过本模块 encode 在同一次 C8 计算中保留 35 项长度谱。verify(observation, name, margin, space=space, method="initial") 仅对前六个原始名字加入当初登记的预测证据。后续名字继续使用 R215。四期附加状态共 6175148 字节。未替换默认。

## R223　支持内的等大子库逻辑判别

[实现](../experiments/osr/set_logistic_verifier.py) · [联测](../experiments/osr/aligned_set_logistic.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r223/report.md)

set_logistic_verifier.Bank，版本 osr-conditional-gallery-logit-c8-v1。复用 R200 单包观测，verify(observation, name, margin, space=space, method="set") 对每个名字按其登记期估计整库成员对数分，叠加 R215 同期证据。binary 用逐名训练后再合成。四期附加状态共 6092756 字节。尚未替换默认。

## R224　整库分数方向与公共尺度

[实现](../experiments/osr/projected_roster_verifier.py) · [联测入口](../experiments/osr/aligned_projected_roster.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r224/report.md)

projected_roster_verifier.Bank，版本 osr-projected-roster-c8-v1。沿用 R200 原始路观测。verify(observation, name, margin, space=space, method="direction") 按名字登记期积分消去中心化分数的长度，R215 同期保护仍在。四期附加状态共 6092612 字节。未替换默认。

## R225　按其他名字预测非本人分数

[实现](../experiments/osr/impostor_precision_verifier.py) · [联测入口](../experiments/osr/aligned_impostor_precision.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r225/report.md)

impostor_precision_verifier.Bank，版本 osr-impostor-precision-c8-v1。沿用 R200 单包读出。verify(observation, name, margin, space=space, method="conditional") 保留 R215 同期保护并加入按名字登记时的背景校正。四期附加状态共 6092644 字节，未替换默认。

## R226　完整响应方向和同机模板

[实现](../experiments/osr/roster_signature_verifier.py) · [联测入口](../experiments/osr/aligned_roster_signature.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r226/report.md)

roster_signature_verifier.Bank，版本 osr-roster-signature-c8-v1。复用 R200 读出。verify(observation, name, margin, space=space, method="pattern") 使用该名字首次登记时的各设备完整响应模板和相关背景。四期附加状态共 6092612 字节。未更换默认。

## R227　短训练字段的非导频六点

[实现](../experiments/osr/edge_coupling_verifier.py) · [联测入口](../experiments/osr/aligned_edge_coupling.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r227/report.md)

edge_coupling_verifier.Bank，版本 osr-stf-edge-coupling-c8-v1。在原 C8 读出的同一条 IQ 上计算频偏补偿后的短训练字段，verify(observation, name, margin, space=space, method="cubic") 使用六个非导频的三阶耦合相位。四期附加状态共 6205908 字节。不读取额外带宽。未替换默认。

## R229　完整整机留出与密度比校准

[实现](../experiments/osr/nested_tilt_verifier.py) · [联测入口](../experiments/osr/aligned_nested_tilt.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r229/report.md)

nested_tilt_verifier.Bank，版本 osr-nested-null-tilt-c8-v2。版本 v2 修复四条支持的内层求解。沿用 R200 读出。verify(observation, name, margin, space=space, method="tilted") 对名字首次登记时的完整响应分作经验密度比校准。四期附加状态共 6092612 字节。未替换默认。

<a id="osr-r230"></a>

## R230　输入单包，返回 R88 名字或拒绝

[完整入口](../experiments/osr/joint_endpoint_verifier.py) · [同包联测](../experiments/osr/aligned_joint_endpoint.py) · [实测](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r230/report.md) · [分开调用](#osr-r220)

使用 N607 的 CVS-RFFI 环境，工作目录为项目下的 `releases/20261230-phase2-osr-aligned-wisig-s2026092701-r230-release`，设置 `PYTHONPATH=.:code`。下例直接加载 26 台状态，也支持 6、11、16。传入 WiSig 的单个 float32 数组，形状为 (2,256)，通道依次为 I、Q。practical 接收窗口已统一补偿 24 点，调用时保持原样。

```python
from experiments.osr.joint_endpoint_verifier import load

model = load("configs/osr_aligned_230.json", 26)

def decide(received):
    result = model.predict_one(received, method="paired")
    return result["candidate"], result["accepted"], result["margin"], result["output"]
```

R88 neighbor 使用 S0Q0 的原始接收映射和同一条原始星上观测，输出单个登记名字。OSR 使用共享的原始路、恢复路和冻结的支持统计，按该名字返回有符号余量。通过时 output 等于提名，拒绝时为 None。示例复现 R215 的同期保护，科研默认 locked_clipped 对照仍保留。例程单次推理只读取当前包与加载的状态，联测时才读取整批查询作效率与一致性检查。

**配套文件。** 运行目录的上一级项目中保留 R88 的原发布包、PAMF、PAGR 和聚合表，分别加载 `runs/20261229-phase2-osr-aligned-wisig-s2026092701-r126/practical` 中的 R88 登记前缀和 `runs/20261230-phase2-osr-aligned-wisig-s2026092701-r220/osr` 的三个 OSR 对应版本文件。26 台包括 18 个 R88 文件及三个 OSR 文件，共 48794897 字节，另有 OSR 核预计算 32714240 字节。文件大小未计网络、解释器及运行内存。登记或切换前核对 ID、名字、版本和读出空间。只更换提名模块时，若输入仍兼容，可调用 R220 的独立验证接口。特征读出改变时须从同一合法支持集建立对应状态，沿用拒识算法。地面原始样本、地面逐条特征、历史评测提名和测试真值均不属于单包推理输入。

## R231　直接训练球面成员判别产生过拟合迹象

[实现](../experiments/osr/angular_member_verifier.py) · [联测入口](../experiments/osr/aligned_angular_member.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r231/report.md)

angular_member_verifier.Bank，版本 osr-angular-membership-c8-v1。每个登记时点临时删去一台，仅用支持样本学习方向与成员浓度。主规则 joint 取首次登记时的整库分并叠加同期保护。末轮附加文件为 2683486 字节。

## R232　先预报新增设备，再更新各项权重

[实现](../experiments/osr/prequential_mix_verifier.py) · [联测入口](../experiments/osr/aligned_prequential_mix.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r232/report.md)

prequential_mix_verifier.Bank，版本 osr-prequential-experts-c8-v1。按已批准批次在上一期模型评估新设备，另做匹配的嵌套留槽来更新五个权重。主规则 balanced 固定使用首次登记时的预测。末轮附加文件 2683490 字节。

## R233　同机协方差与类均值协方差分开估计

[实现](../experiments/osr/two_scatter_verifier.py) · [联测入口](../experiments/osr/aligned_two_scatter.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r233/report.md)

two_scatter_verifier.Bank，版本 osr-two-scatter-predictive-c8-v1。先按八组真实宽度去补零，以 OAS 分开估计类内和均值协方差。主规则 full 比较条件高斯和库外边际。末轮附加文件 2683502 字节。

## R234　单包精度提高登记前拒绝，也误拒已经登记的设备

[实现](../experiments/osr/packet_precision_verifier.py) · [联测入口](../experiments/osr/aligned_packet_precision.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r234/report.md)

packet_precision_verifier.Bank，版本 osr-packet-precision-c8-v1。在 R233 广义特征方向上积分同包 Gamma 精度。主规则 null 只用支持张成内公共噪声，ambient 将其余方向作为尺度观测。末轮附加文件 2683478 字节。

## R235　新增设备在旧库外的特征能量与误匹配

[实现](../experiments/osr/prior_arrival_verifier.py) · [联测入口](../experiments/osr/aligned_prior_arrival.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r235/report.md)

prior_arrival_verifier.Bank，版本 osr-population-before-arrival-c8-v1。按前期的总体分布为新增支持推断设备均值。主规则 conditional 只为有前期的新增名字提供固定补充。末轮附加文件 2683514 字节。

## R236　异机匹配更均匀，真实新名分离度下降

[实现](../experiments/osr/balanced_gallery_verifier.py) · [联测入口](../experiments/osr/aligned_balanced_gallery.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r236/report.md)

balanced_gallery_verifier.Bank，版本 osr-balanced-gallery-c8-v1。屏蔽真名后对行列迭代缩放，主规则 sink 把列偏置加入单包分数，再按首次登记的方向估计额外证据。末轮附加文件为 2683478 字节。

<a id="osr-r237"></a>

## R237　预热后的同形 CUDA Graph 入口

[图重放实现](../experiments/osr/orbit_replay.py) · [联测入口](../experiments/osr/aligned_joint_endpoint.py) · [首次与预热后成本](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r237/report.md) · [输入与登记规则](#osr-r230)

在 N607 的项目目录下，切换到 `releases/20261230-phase2-osr-aligned-wisig-s2026092701-r237-release`。环境和状态文件与 R230 相同，使用 CVS-RFFI、CUDA、`PYTHONPATH=.:code`。下面使用 26 台状态，输入仍为已经过 24 点补偿的单条 float32 数组 (2,256)。

```python
from experiments.osr.joint_endpoint_verifier import load

model = load("configs/osr_aligned_237.json", 26)
result = model.predict_one(received, method="paired")
```

保持 R88 原发布器、PAGR、PAMF 和拒识状态。每个实例按单调用者串行使用。每种形状初次运行会构图，使用期间保留该模型和静态 CUDA 缓冲。单包用 B1，离线联测另用 B64，均无跨包融合或登记回写。该运行路径要求相同 PAMF 分支尺寸和六类分类输出。换前端时仍按 R230 的接口与状态规则分别核对。R237 实测在 26 台预热后每路 8 次，原共享路径中位 634.92 ms，图重放 371.16 ms，峰值保留显存 296 MiB。原 R230 入口及不接 R88 的 R220 单独验证入口保留。

## R238　利用 R88 拼接前得分与原生距离的匹配关系

[实现](../experiments/osr/component_agreement_verifier.py) · [联测入口](../experiments/osr/aligned_component_agreement.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r238/report.md)

component_agreement_verifier.Bank，版本 osr-prefix-agreement-v1。拒识器接收按名字对齐、越大越匹配的六列证据，适配器 single 将 R88 公开的原始分数及五种距离转换成所需方向。verify_one 接收当前 R215 基础余量、该名字登记期的同包证据、该期偏置和名字表。初始附加项为零。四期附加文件合计 46232 字节，未计原登记状态与前缀读出。

## R239　两路一致性的置换标准化与尾秩

[实现](../experiments/osr/component_tail_verifier.py) · [联测入口](../experiments/osr/aligned_component_tail.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r239/report.md)

component_tail_verifier.Bank，版本 osr-empirical-agreement-tail-v1。主规则 student 按库内两个分布在独立置换下的方差作标准化，计算同一名字首次登记时历史参考的右尾秩。四期附加状态共 53056 字节。

## R240　拼接前得分的方向与共同突出名字

[实现](../experiments/osr/component_peak_verifier.py) · [联测入口](../experiments/osr/aligned_component_peak.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r240/report.md)

component_peak_verifier.Bank，版本 osr-concentrated-name-v1。主规则 common 在两种匹配向量分别中心化和标准化后，估计和方向的同名证据。每个增量批次用当时真实的旧库到达支持估计平均密度比。四期附加文件共 55744 字节。

## R241　当前候选由 R88 选中时的零点差异

[实现](../experiments/osr/group_risk_verifier.py) · [联测入口](../experiments/osr/aligned_group_risk.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r241/report.md)

group_risk_verifier.Bank，版本 osr-proposed-group-risk-v1。调用旧库 R88 对新获准支持提名，保存选中名与其他名的分组统计。主规则 group 在首次登记期用同批平均密度比校正 R215 余量。四期附加状态共 51512 字节。

## R242　按库规模换算偏置与全库判别的硬约束

[实现](../experiments/osr/group_transport_verifier.py) · [联测入口](../experiments/osr/aligned_group_transport.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r242/report.md)

group_transport_verifier.Bank，版本 osr-transported-group-risk-v1。主规则 scaled 按原库规模和当前库规模保持选中名的份额与全库平均。附加文件合计 53040 字节。

## R243　旧库获得真实新增设备后的单次修订

[实现](../experiments/osr/delayed_group_verifier.py) · [联测入口](../experiments/osr/aligned_delayed_group.py) · [报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r243/report.md)

delayed_group_verifier.Bank，版本 osr-delayed-cohort-v1。首次登记时使用 R242，下一批批准后，用旧模型对新增设备的匹配情况修订一次。单包 verify_one 读取出生期的同包测量向量与当前已授权历史表。首次和单次修订之后均对照整表重建。四期附加状态 55680 字节。

<a id="osr-compact-revision"></a>

## R243　仅保留主规则的增量校准状态

[精简实现](../experiments/osr/compact_revision.py) · [合成与登记回放测试](../tests/test_osr_compact_revision.py) · [CPU 核验工具](../tools/osr_check_compact_revision.py) · [原始规则](../experiments/osr/delayed_group_verifier.py) · [实测报告](../automation_reports/CV-SincNet/20261230-phase2-osr-aligned-wisig-s2026092701-r243/report.md) · [大小与误差](osr_flow/compact_verification.json)

这是 R243 主规则的等价精简实现，代码提交 `a02e1d95e1`。请在包含该提交的工作树中使用。先加载 R215 的当前登记余量和 R88 的有序名字表。OSR 接收当前 R88 的提名，选取这个名字首次入库时的前缀。同一个接收包在该前缀上的 `raw_scores` 是附加判据需要的唯一打分向量。提名仍然是当前 R88 给出的名字。用户若更换恢复器，仅依赖 R88 原始路的部分无需按恢复器名字改变公式。基础余量与读出空间要按版本对应建立。

### 读取原始快照

```python
from pathlib import Path
import json
from experiments.osr.compact_revision import Snapshot

cfg = json.loads(Path("configs/osr_aligned_243.json").read_text("utf-8"))
space = cfg["capsule"] + "|" + cfg["classifier_ref"] + "|" + cfg["r88_commit"]
n = len(names)
snapshot = Snapshot.from_full(
    project / "runs" / cfg["run_id"] / "osr" / f"state-{n}.npz",
    names, support_ids, space=space, split=cfg["splits"][cfg["stages"].index(n)]
)
```

`project` 是 N607 项目根目录的 Path。默认路径为 `/home/szu2070436088/2510044040/CV-SincNet`。这里的 names 和 support_ids 来自该期已核对的 R88 与 R215 登记状态，按登记顺序给出。读取快照时不打开查询、真值或地面逐条特征。原始 R243 发布目录保留旧代码及状态，新增实现放在当前 Git 分支。核验时将这段新增代码经标准输入装入 N607 的 CPU 进程，在原 R243 工作目录使用既有依赖，未写入或覆盖原发布目录。

### 星上追加和单包验证

```python
snapshot = Snapshot.initial(first_six, first_support_ids, space=space)
snapshot = snapshot.append(
    added_names, added_support_ids, previous_raw_scores,
    previous_winner_indices, space=space
)
snapshot.save(new_path)
snapshot = Snapshot.load(new_path, snapshot.names, snapshot.ids, space=space)
```

`append` 为一次完整的新增批次，按 5、5、10 台追加。每台五条获批支持按设备顺序排列。用更新前的 R88 计算每条新支持的 raw_scores 和实际提名下标，输入矩阵形状为 (5m,n)，下标向量为 (5m,)，m 是新增台数，n 是旧台数。必须使用旧库完整 R88 提名下标，拼接前 raw_scores 的最大位置可能与它不同。更新返回新快照，旧快照保持。原类和新增类都要求版本一致，新文件独占创建。

```python
roster = snapshot.roster_for(current_name)
birth_readout = r88_prefixes[len(roster)].predict_one(mapped_packet)
decision = snapshot.verify(
    current_r215_margin, current_name, birth_readout["raw_scores"],
    roster=birth_readout["classes"], space=space
)
```

`mapped_packet` 是该包原始路的映射和同包 observed_iq。当前前缀与所需前缀相同即可复用当前 R88 的公开读出。当前 R215 余量由 [独立拒识入口](#osr-r220) 的 paired 规则在同一个名字上给出。decision 的 output 是被接收的原名或 None。示例中的调用参数均需来自同一条观测、相同的登记前缀和同一空间版本。诊断规则及各类消融仍使用完整研究状态。

### 精简原理与范围

令 n 为新增设备实际到达前的旧库大小，s 为真实提名对应的方向密度比，o 为其余名字的平均密度比。累计 A=Σs/n 和 B=Σo(1−1/n)。扩至 N 台，新批 m 台，总计观测过 5(N−6) 条新增支持，当前参考值为 [NA+(m−1)B/(1−1/N)]/[5(N−6)m]。上一批的单次校准值由当前到达支持直接计算，之后不再改写。因此只需两个累计数和每批一个对数参考值。初始六台只有一批，首次追加前该值不启用。

| 台数 | 完整校准数组 B | 精简数值 B | 原文件 B | 精简文件 B | 单包验证数 |
|---|---:|---:|---:|---:|---:|
| 6 | 0 | 24 | 5692 | 5964 | 24 |
| 11 | 1400 | 32 | 10396 | 9272 | 48 |
| 16 | 2800 | 40 | 15096 | 12580 | 72 |
| 26 | 5600 | 48 | 24496 | 19188 | 96 |

完整文件和精简文件均计入名字与支持 ID，格式的元数据开销不同。六台时精简文件略大。切勿把 48 字节当作整个拒识系统的存储量。N607 原四期快照配合 240 条合成得分向量，覆盖所有可用前缀组合，最大余量差 5.56×10⁻¹⁶ 以内，接收或拒绝无变化。该检查只验证功能。R243 正式 AUROC 和外推约束均沿用原联测，未用精简实现重跑正式查询。
