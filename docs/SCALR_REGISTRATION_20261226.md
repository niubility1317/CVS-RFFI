# SCALR 连续注册与单条判别

统一入口为 [scalr_registration.py](../experiments/pamf_phase2_practical/scalr_registration.py)。支持本轮 P01 开发、P02/P03 独立复验与单独的多预算接口。接收机各自持有独立状态。闭集始终对所有在册身份竞争，未启用拒识。

[R88 同条支持近邻与相位去重](#r88-同条支持近邻与相位去重)提供联合近邻输出。[R86 多分支判别与等距标签对齐](#r86-多分支判别与等距标签对齐)在 R82 中引入等距几何校正。[R84 七路投影差值与等距原型](#r84-七路投影差值与等距原型)新增等距标签输出。[R82 原始判断保护与跨组相位校正](#r82-原始判断保护与跨组相位校正)沿用 R80 双距离接口。[R80 旧类候选确认与互补重排](#r80-旧类候选确认与互补重排)与 [R78 双相位与分支重排](#r78-双相位与分支重排)提供主原型及辅助七路距离。七路读出见 [R76 七路 PAMF 与双空间判断](#r76-七路-pamf-与双空间判断)。四视图距离见 [R74 四视图原型](#r74-四视图原型)。前版距离接口见 [R72 双映射判别与原型距离](#r72-双映射判别与原型距离)。[R70 共享相位估计与可选旧类纠错](#r70-共享相位估计与可选旧类纠错)。前一版见 [R68 新类近邻重排与三路核对](#r68-新类近邻重排与三路核对)。R57 后续研究见 [支持盲估周期与初始判断保护](#r60-支持盲估周期和-r64-初始判断保护)。R52 后续优化见 [R57 双重核对](#r57-旧类双重核对)和 [R54 多延迟联合判别](#r54-多延迟联合判别)。在 N607 进入本行的 `releases/<run>-release` 目录，从相应发布代码导入。示例的 iq 使用当前获准处理的原始记录。

## R88 同条支持近邻与相位去重

使用 `Registration.start(..., path="S0Q0", readout="neighbor")`，按 R86 的同一调用约定逐批追加真实支持并以 `readout="neighbor"` 重载。每台接收机使用独立状态，每类五条物理记录，R86 的归一化、七路 PAMF 权重、相位与四视图模型随当前前缀重新拟合。原始频带核和 PAMF 表征必须来自同一条收到的 IQ。单条 `observed_candidates` 只使用当前观测和该接收机的注册状态，未使用 DURA。

令 U 为原始频带投影核，L 为七路 PAMF 加权核。对每个身份 c 逐条计算乘积，再取最大值 M_c=max(U·L)。相位条件票为 T_c=max L/(1+(d/w)²)，其中 d 为相位弦长，w 为域估计样本内同类对的中位弦长。两者都按身份分别取最大值。每条物理记录在乘积内对齐，支持顺序不影响公式。

历史和本批的首选分别记 p、q。若 M 首选属于二者且 p 为历史新增，历史组统一加 tanh(标准化 M[p]−标准化 M[q])。若 p 为原旧，仅当 M 选 p、T 与即时判别均不选 p 时启用该项保护。若岭嵌入与即时判断在组内有冲突，原始频带最近类须获岭嵌入、原七路距离或平均相位中至少一方确认，且与 T 不同，才补入组内最近频带证据。分组重排保留组峰值。所有标准化仅针对同一观测。`correct_old=False` 保留原六类组内起点排序。

|新增字段|含义|
|---|---|
|`neighbor_distances`|按注册顺序给出 √(2−2M_c)，数值越小，最近一条联合匹配记录越近|
|`neighbor_rival`|排除当前分类首选后最近的竞争身份|
|`neighbor_gap`|竞争身份距离减去当前首选距离，负值表示联合近邻与主判别发生冲突|

等距标签、四视图和七路距离分别保留。近邻距离受每类支持条数影响。已知类结果见[同条支持交互分析](SCALR_NEIGHBOR_20261227.html)，当前接口保持 `rejection_enabled=False`，拒识阈值由独立任务验证。近邻相位身份排除对照只在联测时额外拟合，不进入单条部署。

## R86 多分支判别与等距标签对齐

使用 `Registration.start(..., path="S0Q0", readout="align")`，按原始六类、追加五类、再五类、再十类的顺序演进，每台接收机每个身份五条物理支持。按 `readout="align"` 重载，目录和单条接口同 R84。PAMF 仍含三个 SIG-TIME 视图和融合身份、时频及 PA 分支，沿用 R82 的七路判决，未使用 R84 的双投影差值。原始 IQ 直接进入冻结模型，无 DURA。

记当前前缀四视图核的白化岭嵌入为 z。等距目标为 √2 e_c，标签项到两个身份目标的平方距离之差由相应两列的 z 分差决定。R86 在历史组和本批分数中各选一名，若 z 首选是二者之一，且历史首选为曾新增的身份或 z 与即时判断有分歧，则对历史分数统一加入标准化 z 分差的 tanh。范围为 −1 至 1。

随后在原旧、历史新增、本批新增三组内独立比较等距原型最近类、即时分类首选和双相位均值首选。三者一致时用组内标准化 z 加到对应分数上，组峰值保持不变。每次标准化只跨该观测的相关类别列。`correct_old=False` 禁用原始六类重排。原型距离保留 R84 的 `simplex_distances`、`simplex_rival`、`simplex_gap` 和 `simplex_separation`，并行提供 `prototype_distances` 和 `native_distances`。已知类首选仍由 `scores` 决定，`rejection_enabled=False`。见[等距标签交互比较](SCALR_ALIGN_20261227.html)。

## R84 七路投影差值与等距原型

使用 `Registration.start(..., path="S0Q0", readout="contrast")`，以每类五条真实支持注册，按当前前缀追加样本。加载采用同名读出，目录传给 `policy_dir`、`correction_dir`、`wave_dir` 和 `budget_dir`。单条原始观测用 `observed_candidates`，保持 `rejection_enabled=False`。原始投影包含完整和 `BASE_` 两套坐标，来自同一条收到的信号。历史源桥含源端配对训练，本轮无 DURA 推理和恢复输入。

R82 所用的七路为三视图 SIG-TIME 的 C4/C8 组合、融合身份、时域、频域和 PA。R84 在每路内将两套单位坐标作差再归一化，与前缀支持按类均值点积。对历史组首选与本批首选的有符号竞争，若 PA 残差首选为两者之一且有原七路、四视图或双相位中的一项确认，则用 PA 残差，否则用七路平均。每步只加半个 tanh 分差。历史新增和本批内，原七路与双相位、即时分类均有冲突且残差均值支持三者之一时才重排，保留组峰值。原六类继续沿用 R82 的纠错与保护。`correct_old=False` 关闭原六类内部纠错。四个前缀的模型只依赖该接收机当时的支持，查询间无共享状态。

|字段|含义|
|---|---|
|`scores`、`candidate_order`|所有已注册类的主判别分数和降序索引|
|`prototype_distances`、`native_distances`|原四视图和独立七路距离，按注册次序|
|`simplex_distances`|白化距离平方加岭嵌入到 √2 倍单位基向量的距离平方，然后开方|
|`simplex_rival`、`simplex_gap`|排除分类首选的最近异类名称，其距离减首选距离，负值表示距离与分类有冲突|
|`simplex_separation`|首选与该竞争类的原型间距，平方为白化原型间距平方加 4|

新读出明确保留白化空间的观测残差。等距约束只作用于标签空间。三种距离尺度不同，后续拒识可选择接入，本轮未定阈值。[配对联测和类间隔](SCALR_CONTRAST_20261227.html)提供已知类上的对应证据。

## R82 原始判断保护与跨组相位校正

执行提交 `85bc913c2c5e04a7c5bbc9133492e07d3aa9401e`。使用 [R82 实现](../experiments/pamf_phase2_practical/milkr/scalr_renew.py)和[交互式对照](SCALR_RECONCILE_20261227.html)。[开发 R82](../automation_reports/CV-SincNet/20261227-phase2-scalr-reconcile-mix03-s2026092701-r82/report.md) 和 [复验 R83](../automation_reports/CV-SincNet/20261227-phase2-scalr-reconcile-mix02-s2026092702-r83/report.md) 使用同一算法。复验配置为 `configs/pamf_phase2_scalr_fresh_reconcile_20261227.json`，状态使用 `S0Q0/<pool>/MIX02/<rx>`。

正式输入为 WiSig 受扰原观测，每类 5 条物理支持。使用相应独立发布目录中的 `Registration.start` 或 `Registration.load`，将 `readout` 设为 `"reconcile"`，开发组配置 `configs/pamf_phase2_scalr_reconcile_20261227.json`，对应 `S0Q0/P01/MIX03/<rx>/reconcile-{n}.npz` 和同前缀的 local、wave、resample、pressure 状态。保留四视图与七路独立距离、分支权重、组间分差和原始得分。单条调用仍为 `observed_candidates`，拒识和 DURA 关闭。开发组的两份状态与复验 P02、P03 各一份状态均由 16 类恢复后追加到 26 类，单条与重复批量输出最大绝对差小于 1.2×10⁻¹²。

### 原始组保护

给定六类起点首选 b 和 R80 本轮原始组拟改判身份 c，冻结 PAMF 头给出旧类概率 π。如果 π(b)>π(c)，并且本轮即时分类在原始组内的首选也不是 c，则保留 B 的相对排序；其余采用 R80。每次从起点重建并保持原始组峰值，防止跨轮重复累加。仅在原始六类内比较冻结头概率，历史新增与本批继续各自使用 R80 的互补重排。

若历史首选 p 是经核对保留的旧类改判，且四视图和相位辅助都选 p，就按改判后的原始组首二分差的双曲正切给历史组额外支持。若恢复原判后 p=b 且 R74 的分歧项未激活，用 tanh(P[p]−P[q]) 表达当前联合相位估计对 p 和本批首选 q 的偏好。两项额外变化互斥，单项幅度上限 1。关闭 `correct_old` 保留 B 排名，恢复原判的相位竞争仍在。保留排序和额外奖励与残差替代的分步对照。决策一致性研究参照 [Yan 等的模型更新错误分析](https://openaccess.thecvf.com/content/CVPR2021/papers/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.pdf)，本轮规则直接比较冻结输出，无额外训练。

### 支持压力试验与复现

`python -m tools.scalr_rotate_support <local_artifacts> <cache> --build <rx> --first 1 --count 24 --fit-shots 3` 使用 P01 的 R20 和 R28 已注册支持，每类留出一条并再排除一条，以三条重建各阶段。每台接收机分别运行，`--fit-shots 4` 复用同一留出记录，已有的四条拟合缓存只需追加 19 至 24。用 `python -m tools.scalr_support_stress <cache> <new.csv>` 生成[成对压力统计](SCALR_RECONCILE_STRESS_20261227.csv)。轮换复用同一批支持，无查询拟合，回放省去只在正式五条拟合启用的压力项。

`python -m tools.scalr_label_permutation <local_artifacts> <new.csv> --reconcile` 生成[类别编号置换结果](SCALR_RECONCILE_PERMUTATION_20261227.csv)。两接收机四个前缀首选变化均为 0。对正式报告目录使用 `python -m tools.scalr_paired_omission <报告目录...> --primary reconcile --output <new.csv>` 重建[剔除统计](SCALR_RECONCILE_OMISSION_20261227.csv)，再执行 `python -m tools.scalr_exchange_report <报告目录...> --primary reconcile --omission <上述统计.csv> --html docs/SCALR_RECONCILE_20261227.html` 重建离线交互页。

### 原型距离对照

运行 `python -m tools.scalr_distance_stress <local_artifacts> <cache> <new.csv>` 可重建[小样本原型距离分析](SCALR_RECONCILE_DISTANCE_20261227.csv)。它以当前折支持核和查询对支持的内积表达 R74 联合空间，留一记录只在本折评价。训练 Gram 矩阵为白化核加岭嵌入内积，计算单条观测的自身范数，无测试样本两两运算。每折原距离均与原始实现及物理留出缓存核对。

令每类 K 条支持的样本方差迹为 v。对照平方距离加减 v/K，减法按零截断。其他对照为各类中心与观测分别单位化、先减当前训练支持全局均值再做单位化、将每条居中支持单位化后再取均值。类别协方差方案使用类内散布与总体类内方差迹乘单位阵之和，按 Woodbury 恒等式在每类的 K 维空间计算逆矩阵作用。方法动机参考 [SimpleShot](https://arxiv.org/abs/1911.04623) 和 [Bateni 等的正则化协方差方法](https://openaccess.thecvf.com/content_CVPR_2020/papers/Bateni_Improved_Few-Shot_Visual_Classification_CVPR_2020_paper.pdf)。本次公式作用于冻结四视图核的联合空间，结果只度量已知类分离。

## R80 旧类候选确认与互补重排

执行提交 `edd907ca537bd841d815e5916604d0f2f8610f00`，见[算法实现](../experiments/pamf_phase2_practical/milkr/scalr_renew.py)与[交互分析](SCALR_ACCORD_20261227.html)。[开发 R80](../automation_reports/CV-SincNet/20261227-phase2-scalr-accord-mix03-s2026092701-r80/report.md) 和 [复验 R81](../automation_reports/CV-SincNet/20261227-phase2-scalr-accord-mix02-s2026092702-r81/report.md) 使用同一算法。复验配置为 `configs/pamf_phase2_scalr_fresh_accord_20261227.json`，使用 `S0Q0/<pool>/MIX02/<rx>`。

R80 在 R78 的相同支持信息和相同状态结构上改变组内判断。始终走单条原始受扰 IQ、冻结 PAMF、原始映射、注册分类；拒识关闭，DURA 关闭。使用下文的 `Registration.load` 或 `Registration.start`，将 `readout` 设为 `"accord"`，在 `S0Q0/P01/MIX03/<rx>` 下使用同一运行的 `accord-{n}.npz` 和其余对应状态，开发组配置为 `configs/pamf_phase2_scalr_accord_20261227.json`。沿用 R78 对应的 `prototype_distances`、`native_distances`、`native_weights` 和类别顺序。遇到类别集合或支持前缀变化，按该接收机对应前缀重新拟合。开发两台及 P02、P03 各第一台接收机使用 16 类状态添加末批，单条输出与原保存版本最大分差小于 1.2×10⁻¹²。四阶段编号同步置换，八个单元均无首选变化。

旧类从 B+P+A 排序，其中 P 为联合相位、A 为仅旧类相位。叠加得到的首选应属于 B+P、B+A、四视图最近原型中至少一项的原六类首选。三者均不支持时回到 B+P 的次序。这条规则不读取发射机名称。可选 `correct_old=False` 保留 B 的内部次序。

历史新增和本批各自比较七路 PAMF 最近原型与相位均值的组内首选。二者相同时采用 R78 的 PAMF 组内修正；二者分歧而 PAMF 与当前分类器一致时，加入当前分类器组内标准化分数；其余保持。组峰值固定，组间沿用 R78。原型与分类首选可以不同。四视图及七路几何的定义保持，以便单独分析分类决策变化。

轮换 1 至 12 已在 R78 使用。另使用 `python -m tools.scalr_rotate_support <local_artifacts> <cache> --build <rx> --first 13 --count 6` 为两台接收机追加轮换 13 至 18。已有 0 至 18 全部缓存后，以 `--report <new.csv> --count 19 --accord` 取代构建参数可重现[轮换表](SCALR_ACCORD_ROTATION_20261227.csv)。相对变化以 R78 逐条输出为参照。用 `python -m tools.scalr_label_permutation <local_artifacts> <new.csv> --accord` 复现[编号置换](SCALR_ACCORD_PERMUTATION_20261227.csv)。仅靠正式汇总文件即可运行 `python -m tools.scalr_paired_omission <R80报告目录> [其他报告目录] --renew <R78报告目录> --output <new.csv>` 重建[剔除统计](SCALR_ACCORD_OMISSION_20261227.csv)。运行 `python -m tools.scalr_cohort_agreement <cache> <new.csv> --accord` 可复现新增轮换的[已知类误判区分](SCALR_ACCORD_AGREEMENT_20261227.csv)。[实际分支系数](SCALR_ACCORD_BRANCH_WEIGHTS_20261227.csv)直接读取同一前缀 `accord-{n}.npz` 中的 `native_weights`。每次移去同一身份的汇总权重，或移去同一接收机的所有支持池，保留各单元自己的类别宏召回与 H 口径。

可在本工作树执行 `python -m tools.scalr_exchange_report <R81报告目录> <R80报告目录> --primary accord --omission docs/SCALR_ACCORD_OMISSION_20261227.csv --html docs/SCALR_ACCORD_20261227.html`，重建包含剔除敏感性与旧类损失滑块的离线交互页。

## R78 双相位与分支重排

代码提交 `a060f3e3373c737515530a9ce16b4a1a1ebc39cb`，参见[判别实现](../experiments/pamf_phase2_practical/milkr/scalr_renew.py)和[交互分解](SCALR_RENEW_20261227.html)。[开发 R78](../automation_reports/CV-SincNet/20261227-phase2-scalr-renew-mix03-s2026092701-r78/report.md) 按固定两单元完成。

在该 run 的独立发布目录内使用下文的 `Registration.load` 和 `observed_candidates`。使用 `readout="renew"`，开发组配置为 `configs/pamf_phase2_scalr_renew_20261227.json`。四个前缀 `n=0,5,10,20` 的 `renew-{n}.npz` 与现有 local、wave、resample 和 pressure 状态同目录，开发组为 `S0Q0/P01/MIX03/<rx>`。每次只加入一个接收机本批已获标签的原始支持。旧类纠正可通过 `correct_old=False` 关闭，此时保留 B 的原始六类次序。冻结 PAMF、原头和原始侧源映射，关闭 DURA 和拒识。

原型主距离为 `four_view_whitened_ridge_v1`，与 R74 的主距离共享数学定义。独立的 `native_distances` 按 `classes` 顺序给出每个原型的七路距离；`native_weights` 按 SIG-TIME 1、2、3、融合身份、时间、频率、功放局部的固定顺序给出七个非负、和为 1 的权重。按下节的非对角对齐估计并向等权收缩一半，每个历史前缀单独保存。主距离和七路距离量纲不同；拒识侧需使用合法校准集单独标定。两台接收机从 16 类载入后追加末批，重复单条推理与 26 类保存状态的最大分差小于 $1.2×10^{-12}$，七路权重和距离字段已回读。

### 更新与竞争

令 P 为当前前缀所有支持估计的相位辅助分数，A 为只用六个原始身份估计的相位辅助分数。两者的分类拟合都用完整前缀标签。原六类从 B+P+A 重新排序，避免在多轮重复累加。历史新增和本批新增分别以 (P+A)/2 的首选与七路原型核对。两者同意时，组内分数加该组内标准化的负七路距离平方。所有重排均保留组峰值。

令 p、q 是当前历史组和本批首选。若四视图首选与相位辅助首选不同，按 R74 原规则处理。若二者相同且等于 p，则加上轮历史首二分差的双曲正切；若相同且等于 q，则减当前本批重排前首二分差的双曲正切。调整只作用于历史组，三种条件互斥，单步幅度至多 1。计算过程仅读一个观测，跨样本统计都来自本接收机当前或更早前缀的支持。

### 可复现的支持轮换

使用 `python -m tools.scalr_rotate_support <local_artifacts> <new_cache> --build <rx>` 为 1-1、14-7 分别生成本地缓存。再用 `python -m tools.scalr_rotate_support <local_artifacts> <new_cache> --report <new.csv>` 导出[汇总](SCALR_RENEW_ROTATION_20261227.csv)。运行 `python -m tools.scalr_label_permutation <local_artifacts> <new.csv> --renew` 可重现[编号置换](SCALR_RENEW_PERMUTATION_20261227.csv)。先固定教师对应列，再同步置换支持、教师列与输出编号，八个前缀单元的预测首选均保持不变。上述回放只使用 P01 的 R20 和 R28 合法支持，省去正式五条支持的压力项，每类四条拟合、一条留出。这些缓存只服务于支持开发。运行 `python -m tools.scalr_cohort_agreement <new_cache> <new.csv>` 可复现[已知类误判区分](SCALR_RENEW_AGREEMENT_20261227.csv)。报告只在预留的六个顺序中比较一致性和相对间隔对已知类错误的分辨率，没有按结果训练融合器或确定拒识阈值。

## R76 七路 PAMF 与双空间判断

执行提交 `71b83c1d1c7bd1125d4526f251bb2fdafef95e19`，见[实现](../experiments/pamf_phase2_practical/milkr/scalr_prism.py)与[交互对比](SCALR_PRISM_20261227.html)。[开发 R76](../automation_reports/CV-SincNet/20261227-phase2-scalr-prism-mix03-s2026092701-r76/report.md) 按固定两单元完成。

沿用下节同一注册和单观测调用，配置 `configs/pamf_phase2_scalr_prism_20261227.json`，P01/MIX03 的状态位于对应运行的 `S0Q0/P01/MIX03/<rx>`。从 B、C 的各前缀载入 `prism-{n}.npz` 及同一前缀其他状态，`readout="prism"`，末轮 `n=20`。原型标识 `pamf_seven_whitened_ridge_v1`。完整的七路距离从 `prototype_distances` 取，按 `classes` 顺序排列。保留首选、最近异类、到两者的距离差、原型对之间的距离。单条推理中的异类指分类首选以外的候选，只有独立评分器知道真实标签。

将每条观测的冻结原始映射按下节方式形成 7 路 128 维特征，三路 SIG-TIME 描述各一份，融合、时间、频谱、功放局部各一份。把 7 个内积核的均值作为四视图中的一个视图，再按 R74 计算白化与岭距离。使用同一历史组首选 $p$ 与本批组首选 $q$，分别在 R74 和七路空间对类别列做负平方距离标准化，得到两组分数 $s_j$，分差 $a_j=\\tanh(s_j(p)-s_j(q))$。保留 R74 的调整条件，另要求 $a_1a_2>0$，再将 $(a_1+a_2)/2$ 加到历史组。两种空间分歧时保持原来的组分差。

全部拟合和状态更新只读本接收机截至当前批的支持；无恢复网络、无未知阈值、无跨接收机共享查询。仅需要七路原型作诊断时，保持原分类器独立，使用同一注册前缀和一致的类别顺序。新距离有独立尺度。主版使用两个空间，额外三个空间服务于消融对照。

[留一回放](SCALR_PRISM_REPLAY_20261227.csv)与[标签置换](SCALR_PRISM_PERMUTATION_20261227.csv)按下节命令将参数改为 `--prism`。两接收机四阶段同步置换后，首选变化均为 0，最大绝对分差小于 $1.3×10^{-11}$。实际从 16 类状态恢复并追加末批后，重复单条预测与 26 类保存状态的最大分差小于 $1.2×10^{-12}$。

运行 `python -m tools.scalr_pamf_branches <local_artifacts> <new.csv> --design` 可复现[因子消融](SCALR_PAMF_FACTORIAL_20261227.csv)。令三个归一化签名核均值为 S，其余身份融合、时间、频谱、PA 核之和为 U，手工 FFT 核为 F。R74 的多层项为 (S+U+F)/6，R76 的为 (3S+U)/7。两个交叉对照为 (S+U)/5 和 (3S+U+F)/8。逐路白化先在每路支持上去除类内方向并重新归一化；后融合在各自空间求距离平方，再取加权均方根。开发脚本验证 (S+U+F)/6 与 R74 原核在训练行和留一行数值一致。全部试验只读物理支持。

## R74 四视图原型

[开发 R74](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix03-s2026092701-r74/report.md) 和 [复验 R75](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix02-s2026092702-r75/report.md) 使用 [四视图实现](../experiments/pamf_phase2_practical/milkr/scalr_concord.py) 和同一代码提交 `40bf0706a79487602bd5c80fd4c6abdaab6ad1bc`。可在[交互页](SCALR_CONCORD_20261227.html)按累计新增数查看已知类间隔和各组误判。所有模型只走受扰原观测，DURA 和拒识关闭，冻结 PAMF，K5。历史 R42 只使用原观测侧冻结映射。

### 接口与判断

使用下节相同的 `Registration.start` 或 `Registration.load` 参数，将 `readout` 设为 `'concord'`，按对应 run 的支持目录载入 `concord-{n}.npz` 及其他状态。每个接收机独立，追加同一接收机的新类，`correct_old=False` 保留 B 的六类排序。预测入口 `observed_candidates` 只接收一条原观测，返回 `prototype_kind='four_view_whitened_ridge_v1'`。全类别距离与 `classes` 按同一顺序排列。分类首选与最近原型可不同，`prototype_gap` 小于零时有其他原型更近。阈值留给拒识模块在合法数据上独立标定。跨版本的空间尺度有差异。

令相位联合估计和旧类估计均值为 $G_a$，冻结 PAMF 多层表示、原始频带及波形核分别为 $G_f,G_b,G_w$。用 $G=(G_a+G_f+G_b+G_w)/4$ 拟合下节的白化与岭映射，联合平方距离等于白化距离平方加两倍原岭嵌入距离平方。所有拟合仅使用当前前缀支持。原始六类内部采用 R70，当前批次采用两路相位平均。仅当白化和联合距离的首选一致且异于相位均值首选时，按历史首选和本批首选的标准化负平方距离差的双曲正切调整历史组。保持本组的相对次序。

两台接收机的末轮状态均由保存的 16 类状态追加到 26 类，单样本与重复、重排预测最大分差小于 $1.2×10^{-12}$。在原位同时置换支持、教师概率列和输出编号，两个接收机四步均无首选变化。[编号检查](SCALR_CONCORD_PERMUTATION_20261227.csv)与[留一重放](SCALR_CONCORD_REPLAY_20261227.csv)使用不同目的的支持试验。前者检验实现，后者验证机制。运行 `python -m tools.scalr_witness_replay <local_artifacts> <new.csv> --concord` 或 `python -m tools.scalr_label_permutation <local_artifacts> <new.csv> --concord`。

### 七路 PAMF 的开发实验

`python -m tools.scalr_pamf_branches <local_artifacts> <new.csv>` 只读 P01 的 R20 和 R28 支持状态。[逐路结果](SCALR_PAMF_BRANCHES_20261227.csv)保留单路、移除单路及组合。每路先在现有 C4、C8 源映射中取有效坐标，再合成单位范数表示。三个 SIG-TIME 描述分列，另有融合表示、时域、频域和功放局部表示。参考响应已在融合路径内。对每个 Gram 核去除对角项并按非对角行和中心化，归一化向量组成行矩阵 $V$，标签一致核同法得到 $t$。自适应对照用 $(VV^T+I)^{-1}Vt$ 的非负部分，归一后与均匀权重各取一半。它借鉴[中心化核对齐](https://www.jmlr.org/papers/v13/cortes12a.html)和[特征依赖度估计](https://www.jmlr.org/papers/volume13/song12a/song12a.pdf)，截断和收缩为本次设计。旧类与新增类别均共用这一组权重。

## R72 双映射判别与原型距离

[开发 R72](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix03-s2026092701-r72/report.md) 与 [复验 R73](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix02-s2026092702-r73/report.md) 使用同一个 [exchange 实现](../experiments/pamf_phase2_practical/milkr/scalr_exchange.py) 和执行提交 `e8aa7356053899aaedf0b97b52785dedf1e054f9`。参考 [距离、竞争与迁移交互页](SCALR_EXCHANGE_20261227.html)。基线为 R70，原观测、原冻结头与 K5 标签预算不变。本轮只接收当前接收机截至本次注册的支持，关闭 DURA，闭集拒识关闭。

### 让类间几何进入判别

同一输入分别使用仅原六类和全部已注册支持估计 R70 的相位模板、弦长尺度和对应白化项。两条路径的分类预算相同。两套相位核与频带核分别取均值，再等权得到共享核 $G$。令 $Y$ 为支持的类别指示矩阵，$M=Y(Y^T Y)^{-1}$，$E=I-MY^T$。由同类残差估计尺度 $\lambda=\operatorname{tr}(EGE)/(n-c)$，在核空间压缩随同一身份多次观测变化的方向。

$
A=E(EGE+\lambda I)^{-1}E,\qquad K=G-GAG,\qquad P=(K+0.1 I)^{-1}Y.
$

对当前一条观测，$q$ 表示其与全部支持的交叉核行，$w=q(I-AG)$。去掉已观测类内变化后，余下的自身能量为 $1-qAq^T$。联合距离采用

$
d_j^2=1-qAq^T+(M^TKM)_{jj}-2(wM)_j+
\left\|wP-(M^TKP)_j\right\|_2^2.
$

第一项空间保留未被类别映射解释的信号，第二项对已注册身份做正则化判别。除绝对距离外，接口还返回赢家与最近竞争原型间的距离。支持增加后更新整个坐标系与全部中心，跨版本不得直接拼接原型或复用距离阈值。

R72 取两套辅助分数的均值，继承 R70 组内保峰重排，向旧类分数加入一半按类别列标准化的负距离平方，再恢复组峰值。若两套映射首选不同，按当前历史组赢家与本批赢家的融合分差执行半幅双曲正切调整。若历史赢家是此前注册的新身份，额外用同一对候选的距离分差做有界调整。分差正负均保留，规则与发射机名称无关。关闭旧类纠错会保留旧类排序和本批重排，组间竞争仍在。

### 向拒识模块交接

在 N607 对应的 `releases/<run>-release` 内使用下节的 R70 例子，按下表替换 `run`、配置与目录，并使用 `Registration.load(..., readout="exchange", n=20, policy_dir=folder, correction_dir=folder, wave_dir=folder, budget_dir=folder)`。各前缀的距离状态在 `exchange-<n>.npz`。单条调用仍为 `observed_candidates(state, iq, reader=reader, bridge=bridge, source_classes=read(rt["source_contract"])["classes"])`。保留原来的 `scores`、`raw_scores`、`local_distances`、`group_gap`、`arrival_gap` 和 `margin`。

|运行|配置|相对运行根目录的状态位置|
|---|---|---|
|`20261227-phase2-scalr-exchange-mix03-s2026092701-r72`|`configs/pamf_phase2_scalr_exchange_20261227.json`|`S0Q0/P01/MIX03/<rx>`|
|`20261227-phase2-scalr-exchange-mix02-s2026092702-r73`|`configs/pamf_phase2_scalr_fresh_exchange_20261227.json`|`S0Q0/<pool>/MIX02/<rx>`|

|新增字段|含义|
|---|---|
|`prototype_distances`|按 `classes` 顺序存放到所有类别原型的绝对距离，数值越小越接近|
|`prototype_rival`|排除分类赢家后距离最近的竞争类别|
|`prototype_gap`|竞争类别距离减去分类赢家距离。负值说明距离与闭集首选发生分歧|
|`prototype_separation`|赢家与该竞争类别两个中心之间的联合空间距离|
|`prototype_kind`|固定为 `whitened_kernel_plus_ridge_v1`，与原局部距离分开使用|
|`correct_old`|新旧纠错运行开关。关闭时用 `replace(state, correct_old=False)`|

`prototype_gap` 可以在单条推理时直接取得。评测表的相对间隔使用真实类别与最近异类的距离，只有冻结预测后的独立评分器可计算。拒识侧应独立校准未知样本阈值。本报告没有未知类召回率、误接收率或风险覆盖率结论。

在两个开发接收机的真实状态上，从 80 条支持追加最后 50 条，比较已保存状态的单条调用与重排批量调用，原型距离长度均为 26，首选与竞争类别不同，绝对分数差不超过 1.17×10⁻¹²，开关两种状态通过复核。已注册支持中的标签、原始头列和批次内部类别同时重排后，590 次判别首选零变化，含多次使用同一记录。

### 保持 R70 闭集判别的距离接口

如需继续使用 R70 的分数和赢家，可在包含 [PrototypeReadout](../experiments/pamf_phase2_practical/scalr_raw_handoff.py) 的工作树加载 R70/R71 原始注册状态。该兼容入口晚于 R72 实验发布，历史发布目录中的旧版代码不含此类。它直接使用 R70 当前前缀的两条辅助映射重建联合距离，无需运行 R72 的竞争规则或读取 R72 的预测。

```python
from experiments.pamf_phase2_practical.scalr_raw_handoff import PrototypeReadout, observed_candidates

# state 是 readout="rephase" 的 R70 注册状态，args 来自下节的冻结模型示例。
prototypes = PrototypeReadout.fit(state)
out = observed_candidates(state, iq, **args, prototypes=prototypes)
```

每次追加注册、重新加载或切换接收机后，基于相应状态调用一次 `fit`。绑定对象只适用于创建它的那份注册状态。每条查询均可复用该对象，不更新任何统计量。省略 `prototypes` 即恢复原始输出。附加字段沿用上表的原型信息，并分别保留 `whitened_distances` 和 `embedding_distances`。竞争类别按 R70 实际赢家重新确定。三种距离平方满足联合距离平方等于两个分量距离平方之和。为保留原判别路径，兼容接口会额外计算距离，时延未计入 R70 历史数字。

运行 `python -m tools.scalr_prototype_readout_audit root output.csv` 可复算[真实支持兼容检查](SCALR_R70_PROTOTYPES_20261227.csv)。两台接收机覆盖 6、11、16、26 类前缀，共核对 22 次单条输出。原有字段逐项一致，分数最大绝对差为 0，距离平方分解最大绝对误差小于 9×10⁻¹⁶。该检查只验证原输出不变与距离一致性，未估计未知类拒识性能。

### 证据与复算

- [支持回放](SCALR_EXCHANGE_REPLAY_20261227.csv) 使用 `python -m tools.scalr_witness_replay root output.csv --exchange`，其中 root 是 R20 和 R28 原始侧支持导出的父目录。24 个短序列和六个完整顺序均有重复，四条拟合、一条留出，省略五条压力项。相对 R70 完整回放旧类增益集中于一个身份，须结合外部接收机复验解释。
- [标签重排](SCALR_EXCHANGE_PERMUTATION_20261227.csv) 使用 `python -m tools.scalr_label_permutation root output.csv --exchange`。
- `python -m tools.scalr_exchange_report <R73报告目录> <R72报告目录> --html output.html` 直接读取独立评分导出。每个报告的 `results/geometry.csv` 按单元、阶段与类索引给出几何统计，`results/attribution.csv` 给出两种替换顺序的平均贡献。相位映射仅估计范围改变时的对照为 exchange_anchor，分类和距离拟合仍使用全部注册类别。
- 对同一个原旧类查询，令 $Y$ 表示限旧类时是否排对首选，$G$ 表示全类判别是否落在原旧组。完整正确事件为 $YG$。比较前后两个版本，采用 $\Delta Y\,(G_1+G_0)/2$ 和 $\Delta G\,(Y_1+Y_0)/2$ 分别归因，两项按身份和单元等权平均后精确相加为全类旧类召回差。该分解描述决策路径，不提供反事实训练因果保证。

## R70 共享相位估计与可选旧类纠错

[开发实验 R70](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix03-s2026092701-r70/report.md) 和 [跨接收机复验 R71](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix02-s2026092702-r71/report.md) 均基于 R64。见[按接收机和注册阶段查看误判变化](SCALR_REPHASE_20261227.html)。算法文件为 [scalr_rephase.py](../experiments/pamf_phase2_practical/milkr/scalr_rephase.py)，执行提交为 `13273bee4b95a2144ad8b5a43e707ea1ddae032e`。这两个实验只走原始观测 S0Q0，拒识关闭。R42 桥接源训练曾有双路配对，此处只使用已冻结的原始侧投影，未调用 DURA 或读取恢复后的样本。

### 共享估计

令单条接收记录为 $x_i(t)$。首先从本接收机截至当前的支持估计重复周期，用相邻延迟估计初始相位斜率 $\omega_i$，得到 $z_i(t)=x_i(t)\exp(-j\omega_i t)$。以归一化的支持集延迟相关 $h_{dt}$ 为参考模板，将单条观测的相关量投影到共享模板上。

$
v_d=\sum_t z_i(t+d) z_i(t)^* h_{dt}^* |h_{dt}|^3,
\qquad \Delta\omega_i=\frac{\sum_d d\,\mathrm{Im}(v_d)}
{\sum_d d^2\max(0,\mathrm{Re}(v_d))}.
$

分母不超过 $10^{-10}$ 时保留原估计。将修正后的斜率投影到首个延迟的单位圆，用同类不同物理记录的弦长中位数估计共用尺度。相位核与原始、去旋转后局部频带核相乘，每加入一批支持都在统一坐标下重算。去旋转只用于核计算，不导出恢复信号。每个身份共用同一公式，随机划分、接收机和设备名称均不进入参数选择。

对旧组，令 $b$ 为同一条输入在 R64 起点 B 的原始六类分数，$u$ 为当前前缀的辅助分数，$s$ 为按 R64 递推后的旧类分数。采用

$
s' = b+u-\max(b+u)+\max(s).
$

每次从原始 B 重算，避免将同一纠正量多次累加。本批新增采用同样的组内峰值约束。当前组峰值保持不变，赢家和分差仍会影响下一轮竞争。因此报告同时列出旧组内部召回 R、全部在册类别竞争时的旧类召回 C 和原始损失 B−C。另以初始六类就启用辅助映射的增强 B 作对照，其 C 与主版相同。

### 单条调用与开关

在 N607 的 `releases/20261227-phase2-scalr-rephase-mix03-s2026092701-r70-release` 中运行以下代码。输入 `iq` 为一条获准使用的原始接收记录，形状为 (2,256)，类型为 float32。

```python
from dataclasses import replace
from pathlib import Path
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import _freeze
from experiments.pamf_phase2_practical.scalr_registration import Registration
from experiments.pamf_phase2_practical.scalr_shared_run import context
from experiments.pamf_phase2_practical.scalr_raw_handoff import observed_candidates

project = Path("/home/szu2070436088/2510044040/CV-SincNet")
run = "20261227-phase2-scalr-rephase-mix03-s2026092701-r70"
config = project / "releases" / (run + "-release") / "configs/pamf_phase2_scalr_rephase_20261227.json"
cfg, rt, _ = context(config)
reader, bridge, _ = _freeze(cfg, rt)
folder = project / "runs" / run / "S0Q0/P01/MIX03/1-1"
state = Registration.load(folder, readout="rephase", n=20, policy_dir=folder,
                          correction_dir=folder, wave_dir=folder, budget_dir=folder)
no_correction = replace(state, correct_old=False)
args = dict(reader=reader, bridge=bridge, source_classes=read(rt["source_contract"])["classes"])
on = observed_candidates(state, iq, **args)
off = observed_candidates(no_correction, iq, **args)
```

默认允许原六类纠错。关闭后保留新增组重排，原六类相对次序与初始一致。开关由部署者固定，查询到来时不按预测是否正确切换。支持状态可共用，追加注册时保留开关，重新从磁盘加载后按部署选择再次设置。R71 使用 `20261227-phase2-scalr-rephase-mix02-s2026092702-r71`、`configs/pamf_phase2_scalr_fresh_rephase_20261227.json` 和相应的 `S0Q0/<pool>/MIX02/<rx>` 目录。每一前缀保留 local、wave 与 rephase 状态，增量前缀另需 resample 和 pressure。

在 R70 两个开发单元上，用 80 条状态追加末批 50 条支持，再与已保存的 130 条状态比较。两种开关均通过真实支持单条与打乱批次的一致性检查，开启时最大绝对分数差 1.11×10⁻¹² 以内。真实支持同步置换标签与冻结头列，四个前缀共 590 次判别，首选变化 0 次，重复观测计入次数。该检查用于发现编号依赖。当前只在 WiSig 实测，周期估计器本身不指定发射机或固定重复延迟，频带、输入长度、骨干及六类起点仍按 WiSig 契约。

### 复算与研究依据

以 `root` 指代 R20、R28 两个支持导出目录的父路径，`output.csv` 为新的输出路径。以下回放均不加载正式查询。每次将每一身份的一条物理记录留出，四条用于拟合，不估计五样本压力项。多个顺序重复使用同一批支持。

- [注册支持回放](SCALR_REPHASE_REPLAY_20261227.csv) 用 `python -m tools.scalr_witness_replay root output.csv --rephase` 复算。
- [身份排除与映射拆分](SCALR_REPHASE_DONORS_20261227.csv) 用 `python -m tools.scalr_rephase_donors root output.csv` 复算。只在末轮支持上做诊断，将被测身份从共享估计中删除，仍使用相同的 26 类四样本分类器。按注册顺序加入 5、10、20 个新身份，单独改变模板或带宽的估计集合。
- [固定旧类模板、只更新尺度](SCALR_REPHASE_SCALE_20261227.csv) 用 `python -m tools.scalr_witness_replay root output.csv --width-only` 复算。此项是支持诊断，不参与正式评分或替换已冻结主版。
- [标签置换](SCALR_REPHASE_PERMUTATION_20261227.csv) 用 `python -m tools.scalr_label_permutation root output.csv --rephase` 复算。
- 用 `python -m tools.scalr_rephase_report <复验报告目录> <开发报告目录> --html <输出路径>` 从独立评分明细生成交互页。去掉 `--html` 和输出路径可导出逐阶段统计。

在目标支持上学习共享比较规则的动机可参见 [Sung 等的关系网络](https://openaccess.thecvf.com/content_cvpr_2018/papers/Sung_Learning_to_Compare_CVPR_2018_paper.pdf)，小样本下的协方差正则化思路可参见 [Bateni 等的任务自适应分类](https://openaccess.thecvf.com/content_CVPR_2020/papers/Bateni_Improved_Few-Shot_Visual_Classification_CVPR_2020_paper.pdf)。这里的相位模板和组内峰值约束为本项目的设计，未训练关系网络。

## 原观测联测的加载入口

新增的 `subband`（R48，R49 复验）和既有的 `spectral`（R43，R44 复验）均已通过各自的独立 P0。R49 调用方式见下文同名小节，每台接收机保留自己的注册状态。以下 R44 示例使用 `5851723780fc2af661b87a526c6a3f5e1a969307` 的完整交接入口，兼容 R43、R44 和 R45 的原观测状态。N607 项目目录为 `/home/szu2070436088/2510044040/CV-SincNet`，解释器为 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python`。代码和状态均在 N607 项目内按运行目录分开存放。注册状态不包含查询真值、拒识阈值或目标训练后的神经网络权重。

以下例子读取 R44 的 P02、2-1 单元。将工作目录设为已发布的 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase2-scalr-guard-mix03-s2026092701-r46-release`，其中包含与 R44 状态匹配的原观测交接代码。分配到的单张物理卡在进程内为 cuda:0。请将 iq 绑定到本次任务获准处理的一条 received IQ，原始形状 (2,256)，数据类型 float32。仅使用当前记录，禁止用查询统计校准。

```python
from pathlib import Path
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import _freeze
from experiments.pamf_phase2_practical.scalr_registration import Registration
from experiments.pamf_phase2_practical.scalr_shared_run import context
from experiments.pamf_phase2_practical.scalr_raw_handoff import observed_candidates

project = Path("/home/szu2070436088/2510044040/CV-SincNet")
run = "20261226-phase2-scalr-confirm-spectral-mix04-s2026092704-r44"
config = project / "releases" / (run + "-release") / "configs/pamf_phase2_scalr_confirm_spectral_20261226.json"
cfg, rt, _ = context(config)
reader, bridge, rule = _freeze(cfg, rt)
source_classes = read(rt["source_contract"])["classes"]
folder = project / "runs" / run / "S0Q0/P02/MIX04/2-1"
state = Registration.load(folder, readout="spectral", n=20, policy_dir=folder,
                          correction_dir=folder, wave_dir=folder, budget_dir=folder)
out = observed_candidates(state, iq, reader=reader, bridge=bridge,
                          source_classes=source_classes)
```

R44 使用 2026092704 的冻结 PAMF 和同种子源投影，R43、R45 使用 2026092701。换到 R45 时同时把 run 和配置换为 `20261226-phase2-scalr-budget-order-mix03-s2026092701-r45` 与 `configs/pamf_phase2_scalr_budget_20261226.json`，按下文 Budget 入口加载。换到 R43 时使用 `20261226-phase2-scalr-spectral-mix03-s2026092701-r43` 和 `configs/pamf_phase2_scalr_spectral_20261226.json`，按下文分别载入支持文件。原 R42 桥在源域拟合时有配对历史，原观测推理全程不调用恢复器。

## 原观测开发目录示例

自 R30 起，本线只接入受扰原观测 S0Q0。查询与注册均以当前接收机唯一固定观测为输入。推理使用冻结 PAMF 与原 R42 桥的原观测投影，默认 engine 为空。桥的历史源端训练用过配对的原观测和恢复观测。本次运行无恢复网络或恢复后输入。

以下目录位于 N607 项目根下，五份状态来自同一接收机、阶段和物理划分。原始 registered support 仍按每类 5 条累计。

```python
from pathlib import Path
from experiments.pamf_phase2_practical.scalr_registration import Registration

def directory(run):
    return Path("runs") / run / "S0Q0/P01/MIX03/1-1"

state = Registration.load(
    directory("20261226-phase2-scalr-local-mix03-s2026092701-r20"), readout="frontier", n=20,
    policy_dir=directory("20261226-phase2-scalr-resample-mix03-s2026092701-r23"),
    correction_dir=directory("20261226-phase2-scalr-pressure-mix03-s2026092701-r25"),
    wave_dir=directory("20261226-phase2-scalr-wave-mix03-s2026092701-r28"),
    frontier_dir=directory("20261226-phase2-scalr-frontier-mix03-s2026092701-r30"),
)
# iq 为 (2,256) 的单条 float32 原观测。reader、bridge 和源类表来自匹配的源合同。
result = state.predict_received(iq, reader=reader, bridge=bridge, source_classes=source_classes)
```

新接收机使用 `readout="frontier"` 和 `path="S0Q0"` 执行 start，每次 append 只传新增类的支持。映射时设置 `include_wave=True`，在特征字典中保留同一原观测的 observed_iq。每次重新估计局部几何、波形投影、组间修正与本阶段保护参数。frontier-5、10、20.npz 与对应支持版本绑定。历史版本只读保留。

## R43 原观测邻频相位和局部谱幅度

[R43 两接收机实验](../automation_reports/CV-SincNet/20261226-phase2-scalr-spectral-mix03-s2026092701-r43/report.md) 使用下列状态。目录函数沿用上例。切换到另一台接收机时，所有目录需同时匹配其物理池、任务和同一接收机。

```python
state = Registration.load(
    directory("20261226-phase2-scalr-local-mix03-s2026092701-r20"), readout="spectral", n=20,
    policy_dir=directory("20261226-phase2-scalr-resample-mix03-s2026092701-r23"),
    correction_dir=directory("20261226-phase2-scalr-pressure-mix03-s2026092701-r25"),
    wave_dir=directory("20261226-phase2-scalr-wave-mix03-s2026092701-r28"),
    budget_dir=directory("20261226-phase2-scalr-spectral-mix03-s2026092701-r43"),
)
result = state.predict_received(iq, reader=reader, bridge=bridge, source_classes=source_classes)
```

新接收机调用 start 时选择 S0Q0 和 spectral，每轮 append 只给新增合法支持。保存 frontiers 中与当轮绑定的 spectral-N.npz。复用旧状态或增量更新均不读取查询统计。每条输出提供类别表、更新版本、全类得分、融合前的波形与局部证据、最近局部距离、组间分差和前二名差。1-1 上从十个新增身份状态追加五十条支持，与重载后 26 类得分最大差约 1.29×10⁻¹²。支持集回放见[次序对照](SCALR_ORDER_SPECTRAL_20261226.csv)。

## R31 排名保持读出

沿用上例的四个原观测支持目录，去掉 frontier_dir 并将 readout 设为 `prefix`。新读出按相同波形与局部判别状态重建 B 和此前各阶段，每轮只有历史组与新增组之间的竞争可以改变首选组。以相同观测计算相邻阶段时，历史类的任意两列分差不变。raw_scores 返回波形分加 0.5 倍六分支局部得分，scores 为全类最终竞争得分。保留完整链各阶段的历史状态。实测 1-1 原观测从 16 追加到 26 类的历史分数平移极差为 8.89×10⁻¹⁶ 以内，增量与重载最大绝对误差 1.76×10⁻¹²。本地单线程读出中位数及 P95 分别为 35.69、38.04 ms。

## R34 分组风险约束

加载 R31 的同一组 S0Q0 状态，readout 改为 `quantile`，另传 `budget_dir`，路径为 `runs/20261226-phase2-scalr-quantile-mix03-s2026092701-r34/S0Q0/P01/MIX03/<接收机>`。阶段文件为 quantile-5、10、20.npz。B 和历史组排序与 R31 同源。每次追加由本轮物理支持内留出重建旧类与历史新增的两个经验边界；查询不参与确定边界。1-1 的 16 至 26 类追加与直接加载最大得分差 1.76×10⁻¹²，单线程本地分类中位数和 P95 为 35.10、42.12 ms。

## R36 累计损失预算

使用原观测 R20、R23、R25、R28 的本机支持状态，readout 取 `survival`，budget_dir 取 `runs/20261226-phase2-scalr-survival-mix03-s2026092701-r36/S0Q0/P01/MIX03/<接收机>`。阶段文件为 survival-5、10、20.npz。约束按 6→11→16→26 类设计。1-1 原观测末批重建与完整加载的最大差 1.76×10⁻¹²。对应单线程 CPU 读出中位数 34.55 ms，P95 36.94 ms，未含 PAMF。

## R38 相对置信度

原观测 R20、R23、R25、R28 目录和 R31 一致，readout 使用 `relative`。无额外注册文件。先前排名保持，新增组内第一、第二候选的分差参与组间判别。初始六类读出同 R31，运行时不需要 R30、R34 或 R36 的阈值文件。1-1 末批重建最大误差 1.76×10⁻¹²，历史平移极差 1.78×10⁻¹⁵；本机单线程 CPU 读出中位数与 P95 为 37.22、39.13 ms。

## R40 有界保护调制

使用 R38 的四份原观测输入目录，readout 设为 `modulate`。历史组的保护量乘以两个候选分差形成的置信度权重，始终在零与 R31 原保护量之间，不另存阈值。原观测 1-1 增量和加载最大绝对差 1.76×10⁻¹²，历史平移极差 8.89×10⁻¹⁶ 以内。本机 CPU 单条读出中位数与 P95 为 34.61、37.66 ms。

## 状态位置

下表中的目录相对于 N607 项目目录下的 `runs`。每个目录再接 `<路径>/P01/MIX03/<接收机>`。路径 `S0Q0` 使用受扰原观测，`S1Q1` 使用同一观测经 DURA v1.0 恢复后的输入。

|读出|运行目录|需要的文件|
|---|---|---|
|local_full|20261226-phase2-scalr-local-mix03-s2026092701-r20|local-0、5、10、20.npz|
|cohort|20261226-phase2-scalr-cohort-mix03-s2026092701-r22|R20 状态与 cohort-5、10、20.npz|
|resample|20261226-phase2-scalr-resample-mix03-s2026092701-r23|R20 状态与 resample-5、10、20.npz|
|admission|20261226-phase2-scalr-admission-mix03-s2026092701-r24|R20 与 R23 的状态，另加 admission-0.npz|
|pressure|20261226-phase2-scalr-pressure-mix03-s2026092701-r25|R20 和 R23 状态，另加 pressure-5、10、20.npz|
|quality|20261226-phase2-scalr-quality-mix03-s2026092701-r27|R20 状态、R25 的 pressure 与本版 quality-5、10、20.npz|
|wave|20261226-phase2-scalr-wave-mix03-s2026092701-r28|R20、R23、R25 状态和 wave-0、5、10、20.npz|

R20 的支持状态保存本机已注册身份的冻结映射及局部读出，加载时按原顺序重建 R13。R22 至 R25、R27 和 R28 的附加文件与 R20 的坐标版本匹配。R18 和 R19 的自有状态加载方法见各自报告。无旧类目标支持的 C0 走 [独立入口](../experiments/pamf_phase2_practical/milkr/scalr_cold.py)。

## 加载和预测

在本线工作树根目录的项目 Python 中运行。以下例子读取本地已交接的 1-1 原观测状态，直接使用一条注册支持检查接口。该检查与正式查询评分相互隔离。

```python
from pathlib import Path
from experiments.pamf_phase2_practical.scalr_registration import Registration

root = Path("E:/type10-7/local_artifacts")
support = root / "20261226-phase2-scalr-local-mix03-s2026092701-r20/S0Q0/1-1"
policy = root / "20261226-phase2-scalr-resample-mix03-s2026092701-r23/S0Q0/1-1"
state = Registration.load(support, readout="resample", n=20, policy_dir=policy)
probe = {key: value[:1] for key, value in state.methods[-1].features.items()}
result = state.predict_one(probe)
print(result["winner"], result["margin"], result["coordinate_version"])
```

`n` 是累计新增数，取 0、5、10 或 20。R24 设 readout 为 `admission`，policy_dir 指向 R23 目录，initial_dir 指向相同路径和接收机的 R24 目录。R25 设 readout 为 `pressure`，policy_dir 指向 R23，correction_dir 指向 R25 同一接收机的目录。R27 设 readout 为 `quality`，policy_dir 指向 R27，correction_dir 指向 R25 同一接收机的目录。R28 设 readout 为 `wave`，policy_dir、correction_dir、wave_dir 分别指向 R23、R25、R28 的匹配目录。使用原 R20 时传 `readout="local_full"`，省略策略目录。R22 传 `readout="cohort"` 和 R22 文件目录。

在 N607 可用 `state.predict_received(iq, reader=reader, bridge=bridge, source_classes=source_classes)` 接受单条形状为 `(2, 256)` 的 float32 星地 received。前端沿用 [启动器](../experiments/pamf_phase2_practical/scalr_shared_run.py) 的实际 runtime、`_freeze` 返回的 reader 与 bridge、源合同六类次序。当前使用原观测，省略 engine 或显式传 `None`。每条只推理一次，无查询更新。只加载与本次源合同一致的冻结模型，具体源路径位于各 run 的 experiment.json。

## 增量更新与拒识交接

新接收机从 `Registration.start(old_classes, mapped, labels, ids, path=path, version=version, fixed=fixed, readout=readout)` 开始，输入本接收机 30 条合法旧类支持。fixed 来自 R42 的 source_selection.json 中的 K1_rule；映射、标签和物理 ID 逐行对应。使用 B 前核对同源 PAMF、原观测 R42 桥和当前数据权限。

`earlier.append(new_classes, mapped, labels, ids, version=coordinate_version)` 返回新对象。仅传本批的类名、同路径的支持映射、在扩展后类表中的连续整数列号和物理 ID。每类 5 条，禁止历史重复。R28 的 start、append 和 predict_one 在原特征字典中另传 `observed_iq`，形状为 (条数, 2, 256)，来自同一次特征提取使用的原观测或 DURA 输出，predict_received 自动生成这一项。更新时重算到达集合的局部度量，保留历史函数作对比。R22 重做支持内留出，R23 重建删样本读出。调用方需要同时为新坐标重新计算拒识参考。

|输出|含义|
|---|---|
|classes、candidate_order、winner|完整类表、从高到低的列号、闭集首选身份|
|path、readout、coordinate_version|输入路径、读出名及接收机支持坐标版本。相同版本可配不同读出，三项一起标识决策|
|raw_scores、scores|六分支局部证据的未分组得分、全类最终竞争得分|
|local_distances|每个身份对当前样本的最近支持距离|
|group_gap、margin|旧类最高分减所有新增类最高分，以及前两名差。B 时组间差为空|
|cohort_stability|R23 至 R25、R27 和 R28 的带符号删样本稳定性，正值偏向历史，负值偏向本批。该值未校准为概率|
|rejection_enabled|固定为 false，拒识决策由 OSR 另行评测|

## 当前原观测独立接收机

[R33 复验](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r33/report.md) 的两个目录分别为 `runs/20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r33/S0Q0/P02/MIX06/2-1` 和 `runs/20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r33/S0Q0/P03/MIX06/2-1`。每次只使用一个目录，加载方式如下。

```python
state = Registration.load(folder, readout="prefix", n=20, policy_dir=folder,
                          correction_dir=folder, wave_dir=folder)
result = state.predict_received(iq, reader=reader, bridge=bridge, source_classes=source_classes)
```

使用 2026092704 原 PAMF、同种子 R42 的原观测源桥和源类表。两个池从头注册，严格使用本池状态。单条预测输入只传一份受扰原观测。R32 在支持阶段技术失败，保留原目录，使用修复后的 R33。

## R35 原观测分组约束复验

[R35 复验](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-quantile-mix07-s2026092703-r35/report.md) 的目录为 `runs/20261226-phase2-scalr-confirm-quantile-mix07-s2026092703-r35/S0Q0/<物理池>/MIX07/<接收机>`。物理池 P02 或 P03，接收机 20-1 或 7-14，PAMF 和源桥均为 2026092703。取匹配单元的完整目录作为 folder。

```python
state = Registration.load(folder, readout="quantile", n=20, policy_dir=folder,
                          correction_dir=folder, wave_dir=folder, budget_dir=folder)
result = state.predict_received(iq, reader=reader, bridge=bridge, source_classes=source_classes)
```

## R37 原观测累计风险复验

[R37 复验](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-survival-mix08-s2026092702-r37/report.md) 的目录为 `runs/20261226-phase2-scalr-confirm-survival-mix08-s2026092702-r37/S0Q0/<物理池>/MIX08/<接收机>`。P02 或 P03，7-7 或 8-8，模型与原观测桥均为 2026092702。取同一单元的完整目录作为 folder。使用 readout="survival" 和该目录的 survival 阈值；同一目录的 quantile 文件仅供 R34 对照。

```python
state = Registration.load(folder, readout="survival", n=20, policy_dir=folder,
                          correction_dir=folder, wave_dir=folder, budget_dir=folder)
result = state.predict_received(iq, reader=reader, bridge=bridge, source_classes=source_classes)
```

## R39 五台接收机的原观测入口

[R39](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-relative-mix01-s2026092702-r39/report.md) 的原观测状态位于 `runs/20261226-phase2-scalr-confirm-relative-mix01-s2026092702-r39/S0Q0/<物理池>/MIX01/<接收机>`。物理池 P02 或 P03，接收机 2-1、20-1、7-14、7-7 或 8-8。使用 2026092702 的 PAMF、同种子 C4/C8 原观测投影与源类表。每次只使用对应单元的 folder。

```python
state = Registration.load(folder, readout="relative", n=20, policy_dir=folder,
                          correction_dir=folder, wave_dir=folder)
result = state.predict_received(iq, reader=reader, bridge=bridge, source_classes=source_classes)
```

## R41 五台接收机的原观测保护调制

[R41](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-modulate-mix02-s2026092703-r41/report.md) 状态在 `runs/20261226-phase2-scalr-confirm-modulate-mix02-s2026092703-r41/S0Q0/<物理池>/MIX02/<接收机>`。物理池为 P02、P03，接收机为 2-1、20-1、7-14、7-7、8-8。使用 2026092703 的 PAMF 和同种子原观测源投影。folder 为同一个物理池与接收机的状态目录，推理时只提供当前单条受扰原观测。

```python
state = Registration.load(folder, readout="modulate", n=20, policy_dir=folder,
                          correction_dir=folder, wave_dir=folder)
result = state.predict_received(iq, reader=reader, bridge=bridge, source_classes=source_classes)
```

## R44 十单元原观测独立复验

[R44](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-spectral-mix04-s2026092704-r44/report.md) 使用 2026092704 的冻结模型。在 N607 项目根下取 `folder = Path("runs/20261226-phase2-scalr-confirm-spectral-mix04-s2026092704-r44/S0Q0/<物理池>/MIX04/<接收机>")`。物理池为 P02 或 P03，接收机为 2-1、20-1、7-14、7-7 或 8-8。每个单元自己的文件均在对应目录中。

```python
state = Registration.load(folder, readout="spectral", n=20, policy_dir=folder,
                          correction_dir=folder, wave_dir=folder, budget_dir=folder)
result = state.predict_received(iq, reader=reader, bridge=bridge, source_classes=source_classes)
```

## R45 多预算与逆序回放

N607 的 `runs/20261226-phase2-scalr-budget-order-mix03-s2026092701-r45/S0Q0/P01/MIX03/<接收机>/K<预算>` 保存每个阶段新加入的支持映射和原观测。取接收机 1-1 或 14-7，预算 1、5、10 或 20。读取时按原次序重算分类器，保持真实预算独立。单样本为条件岭和投影核组合，类内残差自由度为零。K5 沿用 R43，K10 和 K20 各用两个、四个互斥五样本组，取全类判别平均。

```python
from pathlib import Path
from experiments.pamf_phase2_practical.milkr.scalr_budget import Budget
from experiments.pamf_phase2_practical.scalr_raw_handoff import observed_candidates

root = Path("runs/20261226-phase2-scalr-budget-order-mix03-s2026092701-r45/S0Q0/P01/MIX03/1-1/K10")
state = Budget.load(root / "forward", n=20)
out = observed_candidates(state, iq, reader=reader, bridge=bridge, source_classes=source_classes)
```

正序可加载 N=0、2、5、10、20。新建或继续注册调用 `Budget.extend(previous, k, new_names, mapped, labels, ids, rule, version)`，第一次 previous 为 None。新增样本按身份连续排列，各自占 K 条。保存增量调用 `state.save_delta(folder, mapped, labels, ids)`。同一条原观测映射提供 observed_iq。任一 K 的支持、状态和查询均不与其他预算混用。逆序终点用 `Budget.load(root / "reverse", n=20)`，复用同预算正序的六类初始状态。输出类表按实际注册次序排列，跨次序比较时按身份名对齐。发布器已在末轮还原原始列序。

### 原观测候选接口

[单条交接代码](../experiments/pamf_phase2_practical/scalr_raw_handoff.py)的 observed_candidates 同时接受 R43、R44 的 spectral 注册状态和上述多预算状态。输入只含与当前注册匹配的冻结 PAMF、原观测投影和一条 float32 原始受扰 IQ，形状为 (2,256)。直接调用 candidates(state, mapped) 则使用同一条记录的既有映射。该接口只返回判别信号，不决定是否拒识。

|字段|含义|
|---|---|
|classes、coordinate_version、candidate_order、winner|当前实际类表、当前坐标标识、候选列次序和首选身份|
|raw_scores、block_raw_scores|当前全类证据，尚未进行历史保护和组内排名拼接。分组版同时提供各组读数|
|scores、block_scores|最终闭集得分及每个分组的得分，与原判别结果一致|
|local_distances、block_distances、distance_kind|多样本采用各块局部距离的逐类最小值，K1 为 1 减四个投影核的平均相似度。不同距离定义单列校准|
|group_gap、arrival_gap、arrival_start|原旧对累计新增的最高分差、历史对本批的最高分差、本批起始列。B 阶段这些字段为空|
|margin、cohort_stability、block_winner_fraction|首二名差、可用时的支持删样一致性、赞同整体首选的分组比例。单组时后一项恒为 1|

此处 raw_scores 是完整的当前证据，含谱核项。历史 Registration.predict_one 同名字段保留原分支含义。切换预算、物理接收机、阶段或坐标时，开集方向应对新注册状态另建匹配的参考统计。单条读取不写入分类器。

## R46 原旧类一致性保护

[R46 开发试验](../automation_reports/CV-SincNet/20261226-phase2-scalr-guard-mix03-s2026092701-r46/report.md)复用 R43 对应接收机的原观测支持文件。将 R43 加载代码中的 readout 改为 guard 即可。预测仍按各阶段分别递推历史，三路都认为同一本批身份最强时免除额外保护，前一轮赢家已是新增身份时同样免除。此方法只改变决策，未新增训练、支持或模型参数。调用 observed_candidates 仍会提供相同定义的保护前后得分。

## R47 一致性保护的独立状态

[R47 复验](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-guard-mix05-s2026092702-r47/report.md)使用第二种子 2026092702。沿用首段代码，工作目录改为 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase2-scalr-confirm-guard-mix05-s2026092702-r47-release`，run 改为 `20261226-phase2-scalr-confirm-guard-mix05-s2026092702-r47`，配置改为 `configs/pamf_phase2_scalr_confirm_guard_20261226.json`。目录为 S0Q0/P02/MIX05/2-1，其他单元按实际物理池 P02、P03 及 2-1、20-1、7-14、7-7、8-8 替换。两种判别共享同目录的支持与谱核权重。使用以下调用载入保护版。

```python
folder = project / "runs" / run / "S0Q0/P02/MIX05/2-1"
state = Registration.load(folder, readout="guard", n=20, policy_dir=folder,
                          correction_dir=folder, wave_dir=folder, budget_dir=folder)
out = observed_candidates(state, iq, reader=reader, bridge=bridge,
                          source_classes=source_classes)
```

读取同一支持上的匹配 R43 判别，只需把 readout 换成 spectral。每种读出分别从 B 向末轮重算历史分数，开集阈值和参考分布由对应方向独立建立。

## R48 局部频带投影

[R48 开发比较](../automation_reports/CV-SincNet/20261226-phase2-scalr-subband-mix03-s2026092701-r48/report.md) 已固定使用原观测 K5 与 R43 相同的物理划分。将本页开头的工作目录改为 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase2-scalr-subband-mix03-s2026092701-r48-release`，run 为 `20261226-phase2-scalr-subband-mix03-s2026092701-r48`，配置为 `configs/pamf_phase2_scalr_subband_20261226.json`。reader、bridge、rule 和 source_classes 均由该次发布匹配的 2026092701 源模型提供。

```python
folder = project / "runs" / run / "S0Q0/P01/MIX03/1-1"
state = Registration.load(folder, readout="subband", n=20, policy_dir=folder,
                          correction_dir=folder, wave_dir=folder, budget_dir=folder)
out = observed_candidates(state, iq, reader=reader, bridge=bridge,
                          source_classes=source_classes)
```

可改为 14-7，或按 N=0、5、10、20 读取同一接收机的前缀状态。新接收机使用 Registration.start，readout 选择 subband，path 选择 S0Q0，后续 append 每轮只接收新增身份的样本和连续编码。B 也需保存 subband-0.npz，C 另保存 subband-5、10、20.npz。该文件保存当前支持拟合的局部核，并在 C 包含匹配的 R43 谱核。原始得分为新方法进行历史保护前的全类证据。历史函数按当前单条记录重算，推理过程中不使用历史查询缓存。

两台实机注册状态分别从 16 类追加到 26 类，直接回载、不同批量重排和单条调用的最大得分差为 9.59×10⁻¹³ 以内。检查记录来自注册支持，拒识关闭。

## R49 开发外接收机的局部频带投影

[R49](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-subband-mix06-s2026092703-r49/report.md) 与 R48 使用相同 subband 判别器，注册状态从各自的物理支持独立建立。N607 工作目录为 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase2-scalr-confirm-subband-mix06-s2026092703-r49-release`，源模型种子为 2026092703。使用本页开头的导入和项目根目录，调用方式如下。

```python
run = "20261226-phase2-scalr-confirm-subband-mix06-s2026092703-r49"
config = project / "releases" / (run + "-release") / "configs/pamf_phase2_scalr_confirm_subband_20261226.json"
cfg, rt, _ = context(config)
reader, bridge, rule = _freeze(cfg, rt)
source_classes = read(rt["source_contract"])["classes"]
folder = project / "runs" / run / "S0Q0/P02/MIX06/2-1"
state = Registration.load(folder, readout="subband", n=20, policy_dir=folder,
                          correction_dir=folder, wave_dir=folder, budget_dir=folder)
out = observed_candidates(state, iq, reader=reader, bridge=bridge,
                          source_classes=source_classes)
```

同一调用适用于 P02、P03 的 2-1、20-1、7-14、7-7、8-8，整套目录应一起替换。对照 R43 和 R13 仅在本轮同一支持上重新建立。严禁将开发池支持状态迁入，或按查询重估窗口、幅度统计与决策尺度。

## R68 新类近邻重排与三路核对

R68 在同一单条观测上执行两步。先用已注册的同类支持对估计全局相位尺度，按相位与局部频带的最近匹配调整本批内部排序，同时保持该组最高分。原始判断与历史赢家一致时，若新赢家未同时取得局部判别、乘积核和近邻中至少两路支持，按上一轮分差对新组统一扣分。起点沿用 R64，新增读出为 `quorum`。每轮从该接收机截至当前的注册支持重新估计，分类器始终采用同一个公式。

执行提交为 `310bed443de8babd2427bfb4b24e92ce298125b5`。下表给出配置对应的运行。示例代码沿用下节的 `Registration.load` 和 `observed_candidates`，对应版本的状态文件为 `quorum-<n>.npz`。

|运行|读出|任务|种子|用途|
|---|---|---|---:|---|
|[R68](../automation_reports/CV-SincNet/20261227-phase2-scalr-quorum-mix03-s2026092701-r68/report.md)|quorum|MIX03|2026092701|支持开发|
|[R69](../automation_reports/CV-SincNet/20261227-phase2-scalr-quorum-mix02-s2026092702-r69/report.md)|quorum|MIX02|2026092702|同划分复验|

在 N607 的 `releases/20261227-phase2-scalr-quorum-mix03-s2026092701-r68-release` 内运行下节的加载示例时，把 `run` 改为 `20261227-phase2-scalr-quorum-mix03-s2026092701-r68`，配置改为 `configs/pamf_phase2_scalr_quorum_20261227.json`，目录后缀使用 `S0Q0/P01/MIX03/1-1` 或 `S0Q0/P01/MIX03/14-7`。R69 对应配置为 `configs/pamf_phase2_scalr_fresh_quorum_20261227.json`，目录后缀为 `S0Q0/<pool>/MIX02/<rx>`。读出由配置的 `primary` 决定。三版均不需要加载恢复器。

在这两台开发接收机上，实测从 80 条支持对应的状态追加末批 50 条，再与直接加载的 130 条完整状态比较。取同一支持记录分别单条推理和重排批量推理，最大绝对分数差在 R64 为 1.174×10⁻¹² 以内，在 R68 为 1.172×10⁻¹² 以内。拒识始终关闭。

在工作树运行 `python -m tools.scalr_witness_replay <支持导出父目录> <新CSV> --quorum` 复算[留一回放](SCALR_QUORUM_REPLAY_20261227.csv)。运行 `python -m tools.scalr_label_permutation <支持导出父目录> <新CSV>` 复算[类别重命名检查](SCALR_QUORUM_PERMUTATION_20261227.csv)。置换保持批次边界并同步置换六类原始头的列，覆盖两台接收机、四个注册阶段以及 R60、R64、R68。1,770 次支持记录判别均未改变首选，同一记录跨阶段和版本重复使用。此项检查针对编号依赖，跨设备表现见各面板正式结果。

## R60 支持盲估周期和 R64 初始判断保护

查看[逐接收机和逐发射机对比](SCALR_R57_20261226.html)。当前证据范围为 WiSig。各发射机共用同一个映射和决策公式。R60 在每轮注册时从当前接收机截至当轮的全部合法支持估计重复周期与相干性窗口，不需要指定发射机专属参数。初始六类也使用相位和两个分开求解的频带乘积核。R64 还会在同一次单条输入上重算关闭相位证据时的初始首选。在适应过程改变了初始判断的情况下，只有当前两路证据都支持新候选时才撤去这项额外保护。

|运行|读出|任务|种子|用途|
|---|---|---|---:|---|
|[R60](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix03-s2026092701-r60/report.md)|periodic|MIX03|2026092701|支持开发|
|[R61](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix08-s2026092703-r61/report.md)|periodic|MIX08|2026092703|同划分复验|
|[R62](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix01-s2026092704-r62/report.md)|periodic|MIX01|2026092704|跨种子复验|
|[R63](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix02-s2026092702-r63/report.md)|periodic|MIX02|2026092702|重建对照|
|[R64](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix03-s2026092701-r64/report.md)|revision|MIX03|2026092701|支持开发|
|[R65](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix08-s2026092703-r65/report.md)|revision|MIX08|2026092703|同划分复验|
|[R66](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix01-s2026092704-r66/report.md)|revision|MIX01|2026092704|跨种子复验|
|[R67](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix02-s2026092702-r67/report.md)|revision|MIX02|2026092702|同划分复验|

在 N607 使用对应行 `releases/<run>-release` 下的代码和配置。R60 的执行提交为 `f1d00065867b477b79ffe68dcd1f8c2d823cca11`，R64 的执行提交为 `fab36c7b4d09851bca9787aca78971a9679c4c4d`。本例为 R61 的 P02 和 2-1。指定一个合法单条原观测 `iq`，维度 (2,256)，类型 float32。

```python
from pathlib import Path
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import _freeze
from experiments.pamf_phase2_practical.scalr_shared_run import context
from experiments.pamf_phase2_practical.scalr_registration import Registration
from experiments.pamf_phase2_practical.scalr_raw_handoff import observed_candidates

project = Path("/home/szu2070436088/2510044040/CV-SincNet")
run = "20261226-phase2-scalr-periodic-mix08-s2026092703-r61"
config = project / "releases" / (run + "-release") / "configs/pamf_phase2_scalr_replay_periodic_20261226.json"
cfg, rt, _ = context(config)
reader, bridge, rule = _freeze(cfg, rt)
source_classes = read(rt["source_contract"])["classes"]
folder = project / "runs" / run / "S0Q0/P02/MIX08/2-1"
state = Registration.load(folder, readout=cfg["primary"], n=20, policy_dir=folder,
                          correction_dir=folder, wave_dir=folder, budget_dir=folder)
out = observed_candidates(state, iq, reader=reader, bridge=bridge,
                          source_classes=source_classes)
```

使用 n=0、5、10 或 20 对应前缀。每轮保留 local、wave 与方法同名的核文件，后三个阶段还需 resample 和 pressure。追加身份时重新估计本前缀的共享映射，再对全部当前支持重新求解。历史前缀保留原图谱，单条查询不影响任何后续查询。raw_scores 为历史保护前的全类证据，scores 为最终闭集分数，拒识关闭。

通用部分是重复估计、相干性加权、双尺度乘积求解与组间判决。当前 PAMF 读入、局部频带投影、六类起点、5 条支持及评估划分仍使用 WiSig 契约。跨波形迁移时应重新匹配原生采样结构和冻结模型，另行检查是否存在可靠重复。当前版本没有跨波形实测结论。

从项目根目录运行 `python -m tools.scalr_witness_replay <支持导出父目录> <新CSV> --periodic` 可复算[注册支持内回放](SCALR_PERIODIC_REPLAY_20261226.csv)。它使用 R20、R28 原始 K5 支持状态，逐身份按物理样本留一，且与正式查询评分分离。

## R57 旧类双重核对

以旧类平均损失不超过 5 个百分点为优先目标时，两个复验均达到目标的版本是 R57。R54 的累计新类召回更高，MIX08 的旧类损失为 5.213 个百分点。保留两种独立读出和原 R52 配置。

[分接收机对照](SCALR_R52_20261226.html)可切换 5、10、20 个累计新增身份。表中的变化以 R52 为共同对照，R57 系列另列相对 R54 的变化。R57 在 R54 基础上只增加一条旧类保护规则。上一轮的原始旧类首选同时得到冻结六类头和多层局部候选分差支持时，历史组得到额外保护。历史新增沿用 R54 的现有保护，所有处理都只使用本条原始观测和当前接收机的合法注册状态。

|运行|读出|模型种子|数据|用途|
|---|---|---:|---|---|
|[R57](../automation_reports/CV-SincNet/20261226-phase2-scalr-endorse-mix03-s2026092701-r57/report.md)|endorse|2026092701|P01 / MIX03|开发|
|[R58](../automation_reports/CV-SincNet/20261226-phase2-scalr-endorse-mix08-s2026092703-r58/report.md)|endorse|2026092703|P02、P03 / MIX08|原 R53 同划分比较|
|[R59](../automation_reports/CV-SincNet/20261226-phase2-scalr-endorse-mix01-s2026092704-r59/report.md)|endorse|2026092704|P02、P03 / MIX01|跨种子复验|

使用提交 `f404b7752690c64749400649054fa3d1c28bdd16`。以 R58 为例，reader、bridge 和 source_classes 均来自 2026092703 的匹配源模型和原始侧投影。每个运行的配置、命令和输出路径见该行报告。

```python
from pathlib import Path
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import _freeze
from experiments.pamf_phase2_practical.scalr_shared_run import context
from experiments.pamf_phase2_practical.scalr_registration import Registration
from experiments.pamf_phase2_practical.scalr_raw_handoff import observed_candidates

project = Path("/home/szu2070436088/2510044040/CV-SincNet")
run = "20261226-phase2-scalr-endorse-mix08-s2026092703-r58"
config = project / "releases" / (run + "-release") / "configs/pamf_phase2_scalr_replay_endorse_20261226.json"
cfg, rt, _ = context(config)
reader, bridge, rule = _freeze(cfg, rt)
source_classes = read(rt["source_contract"])["classes"]
folder = project / "runs" / run / "S0Q0/P02/MIX08/2-1"
state = Registration.load(folder, readout="endorse", n=20, policy_dir=folder,
                          correction_dir=folder, wave_dir=folder, budget_dir=folder)
out = observed_candidates(state, iq, reader=reader, bridge=bridge,
                          source_classes=source_classes)
```

支持初始六类和增量 5、10、20 类，保存每个前缀的 `local`、`wave` 和 `endorse` 文件，增量阶段另需 `resample` 与 `pressure`。只传单条 (2,256) float32 受扰原观测。原始证据和历史保护后的闭集分数分别由 `raw_scores` 和 `scores` 给出，拒识关闭。R57 的身份留出结论沿用同一套 R54 度量消融。核参数的重拟合不读取对照的查询输出。下文支持回放命令会同时复算 R54 和 R57。

## R54 多延迟联合判别

[逐阶段查看旧类损失和新增召回](SCALR_R52_20261226.html)。R54 至 R56 使用同一 `coherent` 读出，执行提交 `59ca7bf484abec9db0d8197ada83d5e54ae871f6`。部署前选择与接收机和支持协议一致的状态。完整运行目录、配置和原始观测来源见各行记录。

|运行|支持池|任务|种子|用途|
|---|---|---|---:|---|
|[R54](../automation_reports/CV-SincNet/20261226-phase2-scalr-coherent-mix03-s2026092701-r54/report.md)|P01|MIX03|2026092701|开发|
|[R55](../automation_reports/CV-SincNet/20261226-phase2-scalr-coherent-mix08-s2026092703-r55/report.md)|P02、P03|MIX08|2026092703|原 R53 同划分比较|
|[R56](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-coherent-mix01-s2026092704-r56/report.md)|P02、P03|MIX01|2026092704|跨种子复验|

R54 把一条固定 IQ 内 80、100、120、140 点延迟的相位换算为共同步长，并将相位核和局部频带核相乘。六类 B 的判别与 R52 相同。注册新身份时，对历史首选分组处理。原始六类用冻结六类头核对，历史新增用当前相位与本批候选比较。只给整个前缀增加同一分差，保留组内已有排序。支持、查询都用 S0Q0，不载入恢复器。

以 R55 的 2-1 为例，使用原有 `reader`、`bridge`、`source_classes` 加载流程，源模型与 2026092703 匹配。

```python
from pathlib import Path
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import _freeze
from experiments.pamf_phase2_practical.scalr_shared_run import context
from experiments.pamf_phase2_practical.scalr_registration import Registration
from experiments.pamf_phase2_practical.scalr_raw_handoff import observed_candidates

project = Path("/home/szu2070436088/2510044040/CV-SincNet")
run = "20261226-phase2-scalr-coherent-mix08-s2026092703-r55"
config = project / "releases" / (run + "-release") / "configs/pamf_phase2_scalr_replay_coherent_20261226.json"
cfg, rt, _ = context(config)
reader, bridge, rule = _freeze(cfg, rt)
source_classes = read(rt["source_contract"])["classes"]
folder = project / "runs" / run / "S0Q0/P02/MIX08/2-1"
state = Registration.load(folder, readout="coherent", n=20, policy_dir=folder,
                          correction_dir=folder, wave_dir=folder, budget_dir=folder)
out = observed_candidates(state, iq, reader=reader, bridge=bridge,
                          source_classes=source_classes)
```

输入为一条 (2,256) 的 float32 原始观测。返回的 scores 已包含历史保护，raw_scores 是保护前的全类证据。拒识关闭，坐标版本随支持前缀更新。各阶段保留 local、wave、coherent 三个状态文件，后三个阶段还需要 resample 和 pressure。读取 n=0、5、10、20 时，保留此前所有阶段在同一目录。用 `Registration.start` 或 `append` 新建状态时只传当前接收机合法支持，按实际新增类顺序接入。模型会重新拟合当前前缀的核参数。

开发诊断可用 `python -m tools.scalr_witness_replay <支持导出父目录> <新CSV> --multi-delay`。需要原 R20、R28 的 P01 MIX03 K5 注册支持导出。[回放表](SCALR_COHERENT_REPLAY_20261226.csv)中的不同次序共用样本。正式评分的物理查询只在全部预测固定后由独立评分器读取真值。

## R50 与 R52 的原观测注册

[分接收机比较](SCALR_BAND_FREE_20261226.html)展示相对 band_free 的变化。R51 已通过独立 P0。R53 的原始旧类和累计新增在十个配对单元均改善，累计旧类损失仍为 8.400 个百分点，超过 P0 上限。两种读出保留独立名称，既有 R48 默认配置不变。

两种方法共用 R48 的六类起点。R50 的 `witness` 加入局部高阶核，再由多层身份分支核对两组候选。R52 的 `cycle` 在一条原始观测内部比较相隔 80 点的样本，增加两个尺度的相位证据。两者都用当前及历史注册支持重建前缀。不同方法的核数量和分类器状态不同，应选用对应目录和读出名称。

|实验|读出|种子|部署路径|运行记录|
|---|---|---|---|---|
|R50|witness|2026092701|S0Q0 / P01 / MIX03|[20261226-phase2-scalr-witness-mix03-s2026092701-r50](../automation_reports/CV-SincNet/20261226-phase2-scalr-witness-mix03-s2026092701-r50/report.md)|
|R51|witness|2026092704|S0Q0 / P02、P03 / MIX07|[20261226-phase2-scalr-confirmwitness-mix07-s2026092704-r51](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirmwitness-mix07-s2026092704-r51/report.md)|
|R52|cycle|2026092701|S0Q0 / P01 / MIX03|[20261226-phase2-scalr-cycle-mix03-s2026092701-r52](../automation_reports/CV-SincNet/20261226-phase2-scalr-cycle-mix03-s2026092701-r52/report.md)|
|R53|cycle|2026092703|S0Q0 / P02、P03 / MIX08|[20261226-phase2-scalr-confirm-cycle-mix08-s2026092703-r53](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-cycle-mix08-s2026092703-r53/report.md)|

从表中选取一条记录，使用该行 N607 发布目录和配置加载冻结的 reader、bridge 和 source_classes。下面以 R51 的 P02 和接收机 2-1 为例，切换到其他运行时同时更换 run、method、pool、episode、rx 和匹配的源模型。

```python
from experiments.pamf_phase2_practical.scalr_registration import Registration
from experiments.pamf_phase2_practical.scalr_raw_handoff import observed_candidates

run = "20261226-phase2-scalr-confirmwitness-mix07-s2026092704-r51"
method, pool, episode, rx = "witness", "P02", "MIX07", "2-1"
folder = project / "runs" / run / "S0Q0" / pool / episode / rx
state = Registration.load(folder, readout=method, n=20, policy_dir=folder,
                          correction_dir=folder, wave_dir=folder, budget_dir=folder)
out = observed_candidates(state, iq, reader=reader, bridge=bridge,
                          source_classes=source_classes)
```

使用 n=0、5、10、20 选取同一接收机同一划分的前缀。新建时以 `path="S0Q0"` 和对应 readout 调用 `Registration.start`，其后只追加这批新增的物理记录与连续编码。每个阶段都保留 `local`、`wave` 与方法名开头的核状态，后三阶段另需 `resample`、`pressure`。核内含该阶段支持形成的投影参数，增量接入时对当前支持全集联合重拟合。单条输入为 (2,256) float32，推理无恢复器、无拒识。返回的 scores 保留历史顺序，raw_scores 是应用历史保护前的证据，两个版本的分数尺度各不相同。

[支持内回放计数](SCALR_BAND_FREE_REPLAY_20261226.csv)只使用 P01 MIX03 的注册样本。可从项目根目录运行 `python -m tools.scalr_witness_replay <原始支持导出父目录> <新CSV路径>`，父目录下需有 R20、R28 两个原始运行的 S0Q0 支持导出。该脚本不读查询文件。复验按本单元的固定支持重建，不导入开发接收机的任何拟合状态。

每个发布目录为 `/home/szu2070436088/2510044040/CV-SincNet/releases/<run>-release`。模型配置见对应运行记录，实际加载的前缀目录为 `runs/<run>/S0Q0/<pool>/<episode>/<rx>`。

## 历史 R29 独立接收机

[独立复验](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-wave-mix05-s2026092703-r29/report.md)使用同一接口。设 `folder` 为 N607 目录 `runs/20261226-phase2-scalr-confirm-wave-mix05-s2026092703-r29/S1Q1/<物理池>/MIX05/<接收机>`。物理池为 P02 或 P03，接收机为 7-7 或 8-8。复验为每个单元重新生成本单元全部文件，可以直接执行下列调用。

```python
state = Registration.load(folder, readout="wave", n=20, policy_dir=folder,
                          correction_dir=folder, wave_dir=folder)
```

使用 2026092703 的 PAMF 与对应种子冻结桥、同一 DURA v1.0。阶段文件只适用于对应单元，使用时按路径、坐标版本、类表以及读出名共同区分。OSR 需在同一支持库上重建本版本对应的拒识参考。

## 验证口径

用实测 1-1 原观测支持，从 16 类状态追加末批 10 类，与直接加载对应 26 类状态比较同一条支持的全类得分，三个读出最大绝对误差 1.13×10⁻¹⁴。单线程本机 CPU，预热两次后同一条支持重复十次，分类读出的中位数与 P95 分别为 R20 19.79/23.19 ms、R22 18.35/21.90 ms、R23 13.02/15.17 ms。R24 实测相同增量与加载最大绝对误差 2.67×10⁻¹⁵，分类读出为 21.68/24.22 ms。R25 从合法的 30 条初始支持逐轮重建，各轮与整链直接加载的最大得分差为 2.67×10⁻¹⁵，末轮读出中位数和 P95 为 13.08/13.50 ms。R27 从 16 类追加至 26 类，最大绝对误差 2.67×10⁻¹⁵，分类读出为 14.55/19.40 ms。R28 对保存的单位能量支持重建末批，最大绝对误差 5.95×10⁻¹³，分类读出为 14.00/14.64 ms。数据用于接口开销检查，未计入恢复、PAMF、拒识或网络传输。正式结果见[跨轮对比](SCALR_PROGRESS_20261226.md)。
