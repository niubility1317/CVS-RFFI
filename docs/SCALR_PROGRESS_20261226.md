# SCALR 共享域信息与连续注册实验

**当前只使用受扰原观测 S0Q0。** 自 R30 起支持、查询均绕过恢复网络。历史恢复路径和对应独立复验单列保留。当前完整原观测 R42 参考 H 为 57.86%，各开发单元只与同条件对照比较。

## 四视图距离与 PAMF 分支

[交互对比与误判去向](SCALR_CONCORD_20261227.html) · [注册与距离接口](SCALR_REGISTRATION_20261226.md#r74-四视图原型) · [支持留一](SCALR_CONCORD_REPLAY_20261227.csv) · [编号置换](SCALR_CONCORD_PERMUTATION_20261227.csv)

R74 沿用 R70 的原始六类内部次序。原观测经过冻结 PAMF 后，联合相位、PAMF 多层、原始子带和时域波形四个核构建原型。白化与联合距离的首选相同且与相位辅助首选相异时，按两个候选的距离差调整组间竞争。K5、6→11→16→26 类，关闭恢复和拒识。

|面板|分类方法|旧类 %|累计新增 %|H %|宏 F1 %|旧类损失（百分点）|损失 ≤ 5 的单元|
|---|---|---:|---:|---:|---:|---:|---:|
|[R74 开发](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix03-s2026092701-r74/report.md)|R70|82.864|74.556|78.440|74.549|2.921|2/2|
|[R74 开发](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix03-s2026092701-r74/report.md)|R72|82.761|74.610|78.422|74.560|3.024|2/2|
|[R74 开发](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix03-s2026092701-r74/report.md)|R74|82.773|74.694|78.476|74.622|3.012|2/2|
|[R75 复验](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix02-s2026092702-r75/report.md)|R70|80.852|70.486|75.284|70.972|5.308|5/10|
|[R75 复验](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix02-s2026092702-r75/report.md)|R72|80.732|70.605|75.298|71.044|5.429|4/10|
|[R75 复验](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix02-s2026092702-r75/report.md)|R74|80.823|70.584|75.327|71.059|5.337|5/10|

R75 的最近原型识别率提升 7.221 个百分点，P10 由 −0.1137 改善至 −0.0591。相对 R70，累计新增和 H 各提高 0.098、0.043 个百分点，旧类回落 0.029 个百分点。首批旧类保持率 94.982%，未通过 95% 下限，保留 R70 为稳定性基线。复验上，辅助白化分类器共享估计的组别贡献为 +2.457 个百分点，R74 为 −0.004。排序贡献从 +1.394 降至 +0.161，说明辅助收益主要受完整分类路径的竞争规则和已有强判别信息限制。

|面板|原型|相对间隔|间隔 P10|最近原型识别率 %|与 R74 首选一致率 %|
|---|---|---:|---:|---:|---:|
|[R74](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix03-s2026092701-r74/results/geometry.csv)|R72|0.1449|-0.1030|66.790|69.611|
|[R74](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix03-s2026092701-r74/results/geometry.csv)|R74|0.1665|-0.0496|74.774|81.132|
|[R75](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix02-s2026092702-r75/results/geometry.csv)|R72|0.1358|-0.1137|64.366|68.340|
|[R75](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix02-s2026092702-r75/results/geometry.csv)|R74|0.1569|-0.0591|71.587|77.976|

R74 的 2 个配对单元中，R74 相对 R70 分别有 0、2、1 个单元的旧类、新类和 H 提高。旧类错到其他原始身份占 9.179%，错到历史新增占 3.157%，错到本批占 4.891%。联合相位估计相对只用原始六类的旧类净差 -0.016 个百分点。

R75 的 10 个配对单元中，R74 相对 R70 分别有 3、9、7 个单元的旧类、新类和 H 提高。旧类错到其他原始身份占 7.867%，错到历史新增占 5.921%，错到本批占 5.389%。联合相位估计相对只用原始六类的旧类净差 +0.158 个百分点。

间隔为（最近异类距离 − 本类距离）除以两者之和。负的 P10 表示尾部仍有重叠。已知类间隔用于诊断，未知拒识需要单独评测。两支持池可能重复使用部分采集记录。

### PAMF 原生分支的支持集消融

[逐接收机与分支记录](SCALR_PAMF_BRANCHES_20261227.csv)。仅在开发组 P01 的 260 条物理支持记录上，每类轮流留一，其余四条拟合。末轮距离与顺序无关，每条记录仅计一次。替换项只涉及几何中的 PAMF 核，保留相位、子带和波形核。

|距离中的 PAMF 项|接收机 1 正确数|接收机 2 正确数|合计识别率|
|---|---:|---:|---:|
|移除这一项|81|93|66.92%|
|R74 多层组合|90|92|70.00%|
|七路等权|90|97|71.92%|
|七路按支持相关性收缩加权|89|98|71.92%|
|相位和 PAMF 核乘积|89|95|70.77%|

等权组合分开处理三个 SIG-TIME 描述、融合表示、时间、频谱和功放局部表示。独立 FFT 摘要留在 R74 对照。逐一移去上述七路，正确数从 187 变为 185、182、186、185、186、182、186。频谱独立只有 46 条正确，和其他分支互补。相对 R74 的 5 条净增全来自第二台接收机。直接替换完整分类器的距离，三种顺序累计新增正确数从 427/600 降至 425/600。顺序之间重复使用记录，以上属开发证据。

## R70 后续的共享信息与类间距离

[交互分析](SCALR_EXCHANGE_20261227.html) · [原型距离与拒识接口](SCALR_REGISTRATION_20261226.md#r72-双映射判别与原型距离) · [支持留一](SCALR_EXCHANGE_REPLAY_20261227.csv) · [标签置换](SCALR_EXCHANGE_PERMUTATION_20261227.csv)

R72 同时计算旧类估计和联合估计两路分数。用白化核空间与正则化类别嵌入的联合距离修正旧类排序，在两路意见不同或历史新增与本批竞争时有界调整组间分差。R73 为同一算法在 MIX02 两池五接收机上的复验。原观测、每类五条支持、末轮 26 类，拒识关闭。

|运行|方案|末轮旧类|累计新增|H|宏 F1|旧类损失|低于 5 或等于 5 的单元|
|---|---|---:|---:|---:|---:|---:|---:|
|[R72 开发](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix03-s2026092701-r72/report.md)|R70|82.864|74.556|78.440|74.549|2.921|2/2|
|[R72 开发](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix03-s2026092701-r72/report.md)|R72|82.761|74.610|78.422|74.560|3.024|2/2|
|[R73 复验](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix02-s2026092702-r73/report.md)|R70|80.852|70.486|75.284|70.972|5.308|5/10|
|[R73 复验](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix02-s2026092702-r73/report.md)|R72|80.732|70.605|75.298|71.044|5.429|4/10|

R72 相对 R70 的旧类、新类、H 变化分别为 -0.103、+0.054、-0.018 个百分点，2 个单元中分别有 0、1、1 个改善。提前启用增强起点时，R72 的旧类损失为 3.686 个百分点。

R73 相对 R70 的旧类、新类、H 变化分别为 -0.120、+0.118、+0.014 个百分点，10 个单元中分别有 3、10、7 个改善。提前启用增强起点时，R72 的旧类损失为 5.439 个百分点。

R73 在全部 10 个单元提高了新类召回。首批旧类保持率 94.475%，距 95% 下限差 0.525 个百分点，因此没有通过 P0，继续保留 R70 为主基线。R72 的新增原型距离作为独立接口保留，未据本次评分改选消融或重新调整阈值。

### 估计范围与决策路径

相同分类支持下，先改变估计域信息的身份集合，再改变辅助读出和融合。各列为联合相对仅旧类估计的旧类宏召回差，单位为百分点。第一列及中位数来自排除被测旧身份后 3 对 23 个估计身份的对照。其余列为 6 对 26 个身份。两种估计范围的增量没有直接换算关系。

|面板|留出纯核岭|折差中位数|全部身份纯核岭|加入白化混合|完整 R70|完整 R72|
|---|---:|---:|---:|---:|---:|---:|
|[R72](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix03-s2026092701-r72/results/attribution.csv)|+4.893|+5.340|+0.939|+1.199|-0.007|+0.044|
|[R73](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix02-s2026092702-r73/results/attribution.csv)|+4.730|+1.888|+3.536|+3.851|+0.162|+0.217|

复验中，纯核岭按全部原六类估计时的增益为 3.536 个百分点，加入白化后为 3.851。完整 R70 使用更强的起点，且组内重排直接保留当前组峰值。辅助核的组别贡献由 2.457 缩至 0.002，排序贡献由 1.394 缩至 0.160。R72 允许分歧时改变组间决策，联合估计的净增益为 0.217 个百分点，其中排序贡献 0.214，组别贡献仍只有 0.003。这个差值描述联合估计相对各自对照的作用，完整 R72 旧类平均召回仍低于 R70。

### 类间距离与已知类识别

本类距离为 p，最近错误类别的距离为 q，相对间隔为 (q−p)/(q+p)。第十百分位先在各身份内计算，再对身份和单元等权平均。最近距离识别采用独立的最近类别规则，与实际闭集首选的表现分开报告。

|面板|度量|平均相对间隔|间隔 P10|最近距离识别率 %|与主判别一致率 %|
|---|---|---:|---:|---:|---:|
|[R72](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix03-s2026092701-r72/results/geometry.csv)|原局部距离|0.0870|-0.0961|57.067|59.515|
|[R72](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix03-s2026092701-r72/results/geometry.csv)|未白化原型|0.0252|-0.0928|52.070|56.020|
|[R72](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix03-s2026092701-r72/results/geometry.csv)|白化空间|0.0476|-0.0526|63.352|67.088|
|[R72](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix03-s2026092701-r72/results/geometry.csv)|判别嵌入|0.2416|-0.1681|67.275|70.494|
|[R72](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix03-s2026092701-r72/results/geometry.csv)|联合原型|0.1449|-0.1030|66.790|70.207|
|[R73](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix02-s2026092702-r73/results/geometry.csv)|原局部距离|0.0769|-0.0963|54.737|57.794|
|[R73](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix02-s2026092702-r73/results/geometry.csv)|未白化原型|0.0237|-0.0983|52.236|57.938|
|[R73](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix02-s2026092702-r73/results/geometry.csv)|白化空间|0.0451|-0.0578|59.954|65.278|
|[R73](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix02-s2026092702-r73/results/geometry.csv)|判别嵌入|0.2294|-0.1852|65.127|69.568|
|[R73](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix02-s2026092702-r73/results/geometry.csv)|联合原型|0.1358|-0.1137|64.366|69.141|

相对原局部距离，复验组联合原型距离的平均相对间隔从 0.0769 提高到 0.1358，但第十百分位从 −0.0963 降到 −0.1137。弱样本仍有错类靠近问题。几何改善不直接代表未知类拒识改善。

开发支持留一的旧类增益集中在一个身份上。每一版均使用统一规则，正式评分后再统计单个发射机对结论的影响。未读未知类样本，未用查询选择阈值或从消融中重选主版。

## 新增支持与旧类纠错

[交互比较](SCALR_REPHASE_20261227.html) · [数学模型和单条接口](SCALR_REGISTRATION_20261226.md#r70-共享相位估计与可选旧类纠错) · [注册支持回放](SCALR_REPHASE_REPLAY_20261227.csv)

R70 在 R64 基础上用同接收机已注册支持估计相位残差模板和同类离散尺度。可独立关闭旧类重排。R71 是同一算法在两池五台开发外接收机上的复验。每类五条支持，初始六类，依次新增 5、5、10 类。两组均使用原始观测，闭集拒识关闭，映射只从当轮及以前的支持拟合。

B 是起点，R 限定在原六类内判别，C 允许全部 26 类竞争。负的 B−R 表示内部纠错多于误改，负的 B−C 才是最终负损失。召回与 H 用百分数，损失和变化用百分点。先在单元内按身份等权，再在面板内对单元等权。

|面板|方案|B|R|C|累计新类|H|宏 F1|内部损失 B−R|跨组挤出 R−C|最终损失 B−C|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[R70 MIX03](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix03-s2026092701-r70/report.md)|R64|85.785|85.785|81.639|74.597|77.934|74.367|0.000|4.147|4.147|
|[R70 MIX03](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix03-s2026092701-r70/report.md)|关闭旧类纠错|85.785|85.785|81.639|74.623|77.946|74.241|0.000|4.147|4.147|
|[R70 MIX03](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix03-s2026092701-r70/report.md)|仅旧类估计辅助映射|85.785|87.516|82.871|74.532|78.431|74.529|-1.730|4.645|2.914|
|[R70 MIX03](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix03-s2026092701-r70/report.md)|联合估计|85.785|87.498|82.864|74.556|78.440|74.549|-1.713|4.634|2.921|
|[R70 MIX03](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix03-s2026092701-r70/report.md)|提前增强起点|86.447|87.498|82.864|74.556|78.440|74.549|-1.051|4.634|3.583|
|[R71 MIX02](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix02-s2026092702-r71/report.md)|R64|86.161|86.161|80.209|70.718|75.128|70.991|0.000|5.952|5.952|
|[R71 MIX02](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix02-s2026092702-r71/report.md)|关闭旧类纠错|86.161|86.161|80.209|70.617|75.069|70.859|0.000|5.952|5.952|
|[R71 MIX02](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix02-s2026092702-r71/report.md)|仅旧类估计辅助映射|86.161|86.715|80.691|70.491|75.215|70.929|-0.554|6.024|5.470|
|[R71 MIX02](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix02-s2026092702-r71/report.md)|联合估计|86.161|87.018|80.852|70.486|75.284|70.972|-0.857|6.166|5.308|
|[R71 MIX02](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix02-s2026092702-r71/report.md)|提前增强起点|86.171|87.018|80.852|70.486|75.284|70.972|-0.847|6.166|5.319|

R70 相对 R64，旧类 +1.226，新类 -0.041，H +0.506。原始起点下 2/2 个单元损失不超过 5 个百分点，0 个单元为负。仅在旧类间判别，纠正 705 条，误改 351 条。[逐单元对错变化](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix03-s2026092701-r70/results/old_repair.csv)。

R71 相对 R64，旧类 +0.643，新类 -0.232，H +0.156。原始起点下 5/10 个单元损失不超过 5 个百分点，0 个单元为负。仅在旧类间判别，纠正 2663 条，误改 1749 条。[逐单元对错变化](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix02-s2026092702-r71/results/old_repair.csv)。

R71 的十个复验单元中，旧类内部召回有 8 个高于起点，全部类别竞争后的旧类召回有 9 个优于 R64，新类有 2 个优于 R64，H 有 5 个提高。相对 R64，历史新增提高 0.190 个百分点，最后一批下降 0.653 个百分点。首批旧类保持率为 95.002%，接近 95% 的 P0 下限。尚未实现末轮负损失或可靠的新类提升。

### 新身份的独立贡献

前三个差值比较完整判别器中新旧联合与仅用旧类估计辅助映射的结果。后两列是把被测旧身份移出域估计后，保持分类支持相同的辅助核岭对照。前者衡量新增支持在当前系统里的边际作用，后者衡量独立度量能否跨身份迁移。两者的增益应分开解释。

|面板|完整旧类差|完整新类差|完整 H 差|留出旧类差|本批差|
|---|---:|---:|---:|---:|---:|
|[R70](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix03-s2026092701-r70/results/heldout.csv)|-0.007|+0.025|+0.009|+4.893|+4.316|
|[R71](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix02-s2026092702-r71/results/heldout.csv)|+0.162|-0.005|+0.069|+4.730|+4.853|

与只用旧类估计辅助映射相比，R71 完整判别的旧类提高覆盖 7/10 个单元，开发组的平均旧类差则接近零。在复验组逐一移去一个发射机的评分权重，25/26 次旧类差为正，最小值为 −0.017 个百分点。支持跨身份迁移的证据主要来自辅助核，整体提升较小。

两组都有历史对照曝光。预先固定主版和扩展条件，全量预测固定后独立接入真值。原始侧沿用 R42 的冻结源映射，历史源端桥接训练含双路配对，本轮没有调用 DURA。不同支持池和注册顺序可能共享物理记录。未做 LoRa 实验。

在两个开发接收机的[支持内身份排除](SCALR_REPHASE_DONORS_20261227.csv)中，同一 26 类四样本分类器对留出的 60 条旧类支持，辅助映射仅从其他旧类估计时正确 43 条，加入全部新增支持后 45 条，只改变尺度估计时 47 条。在[完整顺序回放](SCALR_REPHASE_SCALE_20261227.csv)中，只更新尺度的旧类正确数为 161，对照为 165，累计新增为 424 对 423。单项改善未稳定转化成完整判别的增益。回放重用了支持样本，不作独立评测。

## R57 后续的通用判别研究

[按接收机和发射机查看比较](SCALR_R57_20261226.html) · [周期回放](SCALR_PERIODIC_REPLAY_20261226.csv) · [原始标签置换](SCALR_LABEL_PERMUTATION_20261226.csv) · [R68 支持回放](SCALR_QUORUM_REPLAY_20261227.csv) · [三版标签置换](SCALR_QUORUM_PERMUTATION_20261227.csv)

R60 由当前注册支持的自相关和相干性估计周期及可用时间位置，两个相位尺度分别与频带核联合求解。R64 在此基础上保护被适应改变的旧类判断。R68 进一步分开新组内部排序与旧类保护，主版在正式查询前固定。发射机没有单独的参数、规则或阈值。主结果限 WiSig 原始单条接收观测。

### 各自起点与末轮表现

**R64 在三组复验中保留了相对 R57 的平均新旧类增益，旧类损失仍高于 5 个百分点。** R68 的两台开发接收机平均损失为 3.787 个百分点，但 1-1 为 5.067，14-7 为 2.507。后者的累计新增比 R57 低 0.125 个百分点。开发平均达到严格条件，两个单元均有单项缺口。

每类 5 条支持，依次新增 5、5、10 类。H 是原始六类和累计新增二十类宏召回的调和均值。先按单元计算，再对单元等权平均。损失用本方法起点减末轮旧类召回，单位为百分点。最后一列统计损失不超过 5 个百分点的单元。

|条件|方法|起点|末轮旧类|累计新增|H|宏 F1|旧类损失|达标单元|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|开发两单元|R57|80.811|77.702|74.235|75.916|73.121|3.109|2/2|
|开发两单元|R60|85.785|80.839|75.027|77.802|74.143|4.946|1/2|
|开发两单元|R64|85.785|81.639|74.597|77.934|74.367|4.147|1/2|
|开发两单元|R68|85.785|81.999|74.406|77.989|74.356|3.787|1/2|
|复验三十单元|R57|80.324|76.132|71.988|73.903|71.400|4.192|23/30|
|复验三十单元|R60|84.767|77.745|73.043|75.226|72.002|7.022|5/30|
|复验三十单元|R64|84.767|78.484|72.652|75.362|72.129|6.283|10/30|
|MIX02 复验子集|R57|81.749|77.878|70.145|73.765|70.243|3.871|8/10|
|MIX02 复验子集|R60|86.161|79.465|71.079|75.001|70.877|6.696|1/10|
|MIX02 复验子集|R64|86.161|80.209|70.718|75.128|70.991|5.952|3/10|
|MIX02 复验子集|R68|86.161|80.602|70.352|75.093|70.768|5.559|4/10|

R64 在 R65 至 R67 的 30 个单元中全部提高了相对 R57 的 H，27 个同时提高了新旧类召回，10 个旧类损失达到目标。R64 相对 R60 旧类提高 0.739 个百分点，累计新增回落 0.391 个百分点。相对 R57 的历史新增召回下降 0.146 个百分点，末批提高 1.474 个百分点。三组中，加入新增支持后对留出旧身份的单项域估计作用分别为 −0.243、+0.302、+0.272 个百分点，方向并不一致。

三十个单元来自三个模型种子及对应的不同注册顺序、两个物理池、五台开发外接收机，部分记录重复。开发和复验分表解释，MIX02 属于上面三组之一。历史参考的源端桥接训练曾包含原始与恢复配对。本次只加载原始侧投影，注册与预测均未调用 DURA。所有候选只用开发支持留一筛查，正式评分未用于调参。

R69 是 R68 的固定复验。与同一批查询上的 R64 相比，R68 的损失少 0.393 个百分点，累计新增少 0.366 个百分点，H 少 0.035 个百分点。相对 R57 有 7 个单元同时提高新旧类召回，4 个单元旧类损失达标，两项交集为 1 个单元。R68 只在一个复验面板上评测，其他两组没有 R68 的结果。

在 [R69 预登记消融](../automation_reports/CV-SincNet/20261227-phase2-scalr-quorum-mix02-s2026092702-r69/report.md) 中，单独做三路核对相对 R64 的旧类召回提高 0.396 个百分点，累计新增下降 0.160 个百分点，H 提高 0.083 个百分点。单独重排没有降低旧类损失，累计新增下降 0.210 个百分点。重排在开发面板的轻微正收益未复现。保留预先指定的主版，消融只作机制说明。

### 新增机制的独立贡献

对照改用直接前一版，保持相同的初始六类分数。各列均为百分点差。逐一剔除发射机仅改变评分权重，竞争类别和已冻结预测保持原样。该检查同时给出最小旧类增益，便于判断降损是否集中在单一身份。不同任务间的增益分别解释。

|运行与对照|面板|旧类差|新增差|H 差|剔除后最小旧类差|剔除后最小 H 差|剔除后 H 提高|
|---|---|---:|---:|---:|---:|---:|---:|
|R64 对 R60|MIX03|+0.799|-0.430|+0.132|+0.461|-0.014|25/26|
|R65 对 R60|MIX08|+0.711|-0.407|+0.139|+0.566|+0.074|26/26|
|R66 对 R60|MIX01|+0.761|-0.404|+0.143|+0.587|+0.061|26/26|
|R67 对 R60|MIX02|+0.745|-0.361|+0.127|+0.612|+0.071|26/26|
|R68 对 R64|MIX03|+0.360|-0.191|+0.056|+0.159|-0.032|25/26|
|R69 对 R64|MIX02|+0.393|-0.366|-0.035|+0.272|-0.090|2/26|

### 按接收机汇总复验

R64 每台接收机覆盖三个面板各两个池，R68 每台只覆盖 MIX02 的两个池。召回与 H 相对同条件 R57，损失变化相对直接前一版。R64 的前一版是 R60，R68 的前一版是 R64。仅在评分后按接收机统计，所有接收机采用同一算法。

|算法|接收机|单元数|旧类差|累计新增差|H 差|平均损失|损失变化|损失达标|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|R64|2-1|6|+2.667|+0.492|+1.503|6.515|-1.042|2/6|
|R64|20-1|6|+3.464|+1.211|+2.247|3.609|-0.587|6/6|
|R64|7-14|6|+1.679|+0.721|+1.155|6.827|-0.682|1/6|
|R64|7-7|6|+2.441|+0.351|+1.361|7.810|-0.818|0/6|
|R64|8-8|6|+1.508|+0.543|+1.031|6.657|-0.566|1/6|
|R68|2-1|2|+3.345|+0.035|+1.497|5.724|-0.462|1/2|
|R68|20-1|2|+3.730|+0.406|+1.832|3.838|-0.242|2/2|
|R68|7-14|2|+2.214|+0.208|+1.057|5.245|-0.306|1/2|
|R68|7-7|2|+3.274|+0.308|+1.722|6.810|-0.619|0/2|
|R68|8-8|2|+1.059|+0.076|+0.532|6.176|-0.335|0/2|

### 分任务与单一身份影响

差值均为本版减同单元 R57 的百分点差。先在单元内对身份等权，再在任务内对单元等权。H 最小差是分别剔除一个发射机的评分权重、重算 H 后的最小增益。该检查保留相同的预测和竞争类别。旧损由每个版本自己的起点减去末轮旧类召回，随起点提高而增大的情况单独报告。

|实验|任务|起点差|旧类差|累计新增差|H 差|宏 F1 差|R57 旧损|本版旧损|H 最小差|H 改善单元|严格目标|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|[R60](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix03-s2026092701-r60/report.md)|[MIX03](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix03-s2026092701-r60/comparison.html)|+4.975|+3.137|+0.792|+1.886|+1.022|3.109|4.946|+1.071|2/2|达到|
|[R61](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix08-s2026092703-r61/report.md)|[MIX08](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix08-s2026092703-r61/comparison.html)|+4.204|+1.283|+0.942|+1.102|+0.374|4.955|7.876|+0.588|10/10|未达到|
|[R62](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix01-s2026092704-r62/report.md)|[MIX01](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix01-s2026092704-r62/comparison.html)|+4.715|+1.969|+1.288|+1.631|+0.796|3.749|6.495|+1.090|10/10|未达到|
|[R63](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix02-s2026092702-r63/report.md)|[MIX02](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix02-s2026092702-r63/comparison.html)|+4.412|+1.587|+0.934|+1.236|+0.635|3.871|6.696|+0.705|10/10|未达到|
|[R64](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix03-s2026092701-r64/report.md)|[MIX03](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix03-s2026092701-r64/comparison.html)|+4.975|+3.937|+0.362|+2.017|+1.245|3.109|4.147|+1.057|2/2|达到|
|[R65](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix08-s2026092703-r65/report.md)|[MIX08](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix08-s2026092703-r65/comparison.html)|+4.204|+1.994|+0.535|+1.241|+0.508|4.955|7.165|+0.664|10/10|未达到|
|[R66](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix01-s2026092704-r66/report.md)|[MIX01](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix01-s2026092704-r66/comparison.html)|+4.715|+2.730|+0.884|+1.774|+0.929|3.749|5.734|+1.185|10/10|未达到|
|[R67](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix02-s2026092702-r67/report.md)|[MIX02](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix02-s2026092702-r67/comparison.html)|+4.412|+2.331|+0.573|+1.364|+0.748|3.871|5.952|+0.783|10/10|未达到|
|[R68](../automation_reports/CV-SincNet/20261227-phase2-scalr-quorum-mix03-s2026092701-r68/report.md)|[MIX03](../automation_reports/CV-SincNet/20261227-phase2-scalr-quorum-mix03-s2026092701-r68/comparison.html)|+4.975|+4.297|+0.171|+2.073|+1.235|3.109|3.787|+1.121|2/2|达到|
|[R69](../automation_reports/CV-SincNet/20261227-phase2-scalr-quorum-mix02-s2026092702-r69/report.md)|[MIX02](../automation_reports/CV-SincNet/20261227-phase2-scalr-quorum-mix02-s2026092702-r69/comparison.html)|+4.412|+2.724|+0.207|+1.328|+0.525|3.871|5.559|+0.780|10/10|未达到|

严格目标同时要求 H 提高，原始旧类和累计新增召回不低于 R57，任意一次剔除后 H 差为正，且旧类损失不超过 5 个百分点。单元数量按物理池和接收机的组合统计，多个任务使用相同接收机并有采集重合。

MIX03 的两台接收机用于支持内开发。MIX08、MIX01 在两池五台开发外接收机上分别使用 03、04 种子和已有冻结预测。MIX02 使用 02 种子，在 R63 中从同一批支持重新建立 R57 和 R60。各方案从前缀支持拟合后逐条预测，不在查询间传递统计量。

两折域估计另行排除被测身份，再使用等量分类支持。该诊断和逐一剔除评分权重回答不同问题。计数与逐身份变化可从各行报告查看。

## R52 的多延迟优化

[按接收机和注册阶段比较](SCALR_R52_20261226.html) · [仅支持样本的留一回放](SCALR_COHERENT_REPLAY_20261226.csv)

R54 以 R52 为固定对照，保留相同的六类起点和历史内部排序。从一条原始接收记录中合并四个延迟的相位，联合比较相位与局部频带。对原六类和历史新增分别核对冻结头预测与相位排名。R57 在同样的核上增加旧类保护，要求冻结源头和当前接收机多层局部读出共同支持上一轮的首选。

目标按末轮原始六类宏召回损失不超过 5 个百分点、累计 20 个新类的宏召回不低于匹配 R52 判断。下表同时给出等权平均和逐单元达标数。召回率按百分数，其余差值和损失按百分点。

|面板|R52 旧损|本版旧损|R52 新类|本版新类|新类差|H 差|宏 F1 差|新旧均改善|达标单元|平均达标|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|[R54 开发](../automation_reports/CV-SincNet/20261226-phase2-scalr-coherent-mix03-s2026092701-r54/report.md)|5.157|3.262|71.816|74.733|+2.917|+2.427|+2.634|2/2|2/2|是|
|[R55 同划分](../automation_reports/CV-SincNet/20261226-phase2-scalr-coherent-mix08-s2026092703-r55/report.md)|8.400|5.213|72.412|74.228|+1.816|+2.580|+2.271|10/10|6/10|否|
|[R56 跨种子](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-coherent-mix01-s2026092704-r56/report.md)|5.871|3.927|70.721|72.903|+2.182|+2.076|+2.034|10/10|9/10|是|
|[R57 开发](../automation_reports/CV-SincNet/20261226-phase2-scalr-endorse-mix03-s2026092701-r57/report.md)|5.157|3.109|71.816|74.235|+2.419|+2.239|+2.422|2/2|2/2|是|
|[R58 同划分](../automation_reports/CV-SincNet/20261226-phase2-scalr-endorse-mix08-s2026092703-r58/report.md)|8.400|4.955|72.412|73.575|+1.164|+2.379|+2.005|10/10|6/10|是|
|[R59 跨种子](../automation_reports/CV-SincNet/20261226-phase2-scalr-endorse-mix01-s2026092704-r59/report.md)|5.871|3.749|70.721|72.245|+1.524|+1.818|+1.770|10/10|9/10|是|

R57 的两组十单元复验都满足平均损失不超过 5 个百分点且累计新类不下降的目标。MIX08 由 8.400 降至 4.955 个百分点，MIX01 由 5.871 降至 3.749 个百分点。相对 R52，两组新类召回分别提高 1.164 和 1.524 个百分点。20 个配对单元的新旧类均提高，15 个单元达到严格目标。分面板统计，未合并为 20 台独立接收机。

R54 保留更多新类召回。R57 相对 R54 用 0.652 和 0.658 个百分点的累计新类召回换得旧类损失再降低 0.258 和 0.177 个百分点。单看第二批新加入的 5 个身份，R57 在两组中较 R52 分别下降 0.360 和 0.520 个百分点。每个阶段的累计新增和末轮历史新增仍高于 R52。

各单元的旧类损失仍有差异。MIX08 中 P02 的 2-1、7-14、8-8 及 P03 的 7-7 超过 5 个百分点，MIX01 中为 P03 的 7-14。原始身份 6-15 的平均损失在两个面板中均最高，分别为 14.889 和 8.494 个百分点。各项结果只用于报告，未用于按身份或接收机设定规则。

R54 以 P01 MIX03 支持进行开发。R55 用 P02、P03 的 MIX08 和 03 种子，逐行引用 R53 同条件预测。R56 换用 MIX01 和 04 种子，逐行重建两套读出。各面板在开发测试前固定。R57、R58 和 R59 分别在 R54、R55 和 R56 的同一划分上复验双重核对。不同任务使用相同的五台复验接收机，历史基准存在采集重合。

## R48 band_free 的后续优化

[逐接收机交互对比](SCALR_BAND_FREE_20261226.html)

每行只与同一批物理查询上的 band_free 比较。前后两列损失来自相同的六类起点。新类指标覆盖累计注册的全部 20 类，H 逐单元计算后取均值。召回和 H 以 % 计，损失及差值为百分点，降损比例为相对百分比。正的降损比例表示改善。

|运行|主版|单元|原损失|新损失|降损比例|基线新类召回|新类召回|新类差|H 差|原旧与新增同时改善|主方案判据|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|[R50 开发](../automation_reports/CV-SincNet/20261226-phase2-scalr-witness-mix03-s2026092701-r50/report.md)|[witness](../automation_reports/CV-SincNet/20261226-phase2-scalr-witness-mix03-s2026092701-r50/comparison.html)|2|5.552|5.531|+0.39%|71.934|71.836|-0.099|-0.043|1/2|通过|
|[R51 复验](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirmwitness-mix07-s2026092704-r51/report.md)|[witness](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirmwitness-mix07-s2026092704-r51/comparison.html)|10|8.158|7.905|+3.10%|69.646|69.979|+0.333|+0.312|7/10|通过|
|[R52 开发](../automation_reports/CV-SincNet/20261226-phase2-scalr-cycle-mix03-s2026092701-r52/report.md)|[cycle](../automation_reports/CV-SincNet/20261226-phase2-scalr-cycle-mix03-s2026092701-r52/comparison.html)|2|5.552|5.157|+7.11%|71.934|71.816|-0.118|+0.120|0/2|通过|
|[R53 复验](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-cycle-mix08-s2026092703-r53/report.md)|[cycle](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-cycle-mix08-s2026092703-r53/comparison.html)|10|9.735|8.400|+13.72%|70.927|72.412|+1.485|+1.409|10/10|未通过|

R51 在 MIX07 通过 P0。与同条件 band_free 相比，末轮累计新增提高 0.333 个百分点，旧类损失相对降低 3.10%，净多判对 737 条。十个单元累计新类均提高，七个单元同时降低了旧类损失。

R53 在 MIX08 的十个单元都降低了旧类损失并提高了累计新增。末轮旧类损失从 9.735 降到 8.400 个百分点，相对降低 13.72%，新增提高 1.485 个百分点，净多判对 3,974 条。P0 只差旧类损失超过上限的 0.400 个百分点。

R50 给局部频带匹配增加高阶核，再用多层身份读出核对前后两位候选。R52 从原始观测直接计算 80 点延迟相位，旧类的额外保护要求多层特征和延迟相位共同支持。两者保留原始 B 读出和每类 5 条的预算。

开发均用 P01 MIX03。复验按各自预登记的其他接收机、两池和种子重建，R51 使用 MIX07 和 04 种子，R53 使用 MIX08 和 03 种子。主方案要求 P0 通过、旧损降低、累计新类下降至多 0.5 个百分点。R52 还要求 H 严格提高。开发测试有历史披露，跨面板的差异包含任务与种子变化。

[注册支持内留一回放](SCALR_BAND_FREE_REPLAY_20261226.csv)仅供假设筛查。原顺序、交错顺序及固定随机顺序使用相同的支持，短序列也有重复，回放正确数按出现次数统计。正式预测前缀只使用截至当轮的本机支持。

## R43 同条件改进试验

R48 在 8 点和 16 点的重叠频带中计算归一化复投影，分别补充初始旧类和后续注册证据。R43 同时提供逐条重新计算的历史竞争分差。两方法接收相同的物理支持和查询，每身份 5 条，序列为 6、11、16、26 类。

|实验|R43 H|R48 H|H 差|旧类差|新增差|宏 F1 差|最弱类差|R43 损失|R48 损失|原旧最低保持|历史新增最低保持|明细|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|[R48 开发](../automation_reports/CV-SincNet/20261226-phase2-scalr-subband-mix03-s2026092701-r48/report.md)|69.470|71.789|+2.319|+2.681|+2.023|+2.377|+0.339|5.829|4.827|97.481|95.741|[分阶段](../automation_reports/CV-SincNet/20261226-phase2-scalr-subband-mix03-s2026092701-r48/results/vs_r43.csv) · [交互](../automation_reports/CV-SincNet/20261226-phase2-scalr-subband-mix03-s2026092701-r48/comparison.html)|
|[R49 复验](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-subband-mix06-s2026092703-r49/report.md)|66.842|69.402|+2.560|+2.849|+2.308|+2.772|+0.271|7.242|6.434|96.131|96.750|[分阶段](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-subband-mix06-s2026092703-r49/results/vs_r43.csv) · [交互](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-subband-mix06-s2026092703-r49/comparison.html)|

预登记主版 R48 在 R49 通过独立 P0。十个单元的原旧、累计新增、闭集 H 和宏 F1 均超过同条件 R43。262,664 条末轮查询净多判对 6,126 条。旧类损失相对降低 11.16%，达到相对降损目标。H 相对提高 3.83%，距 73.526% 的目标还差 4.124 个百分点。两组正确保持仍未到 100%。

低仰角城区 H 从 51.975% 升至 56.127%，仍为最弱场景。最弱设备召回均值仅增加 0.271 个百分点，十个单元中有五个单元该指标上升。7-14 的旧类累计损失为 9.854 个百分点，高于 8 个百分点的原面板要求。各单元损失和正负改判均保留。

H 和保持率用百分数，变化与损失用百分点。目标表按各自匹配的 R43 重算，正向识别指标相对提高 10%，旧类损失相对降低 10%，两组相邻正确保持率均以 100% 为目标。原 P0 作为单独的阶段判据。

开发用已公布的 P01/MIX03 两台接收机，模型种子 2026092701。独立复验用 P02、P03 的 MIX06，种子 2026092703，在五台开发外接收机上重建两个方法。两组仅在各自匹配行内比较，不跨面板相减。R49 与更早的历史研究存在采集来源重合。

[支持回放](SCALR_ORDER_SUBBAND_20261226.csv)只包含注册支持内的分折诊断。R48 的本批正确数为 408/600，R43 为 400/600。两者原正确转错均为 22 条，分母分别是 588 和 576。

## R43 的原观测复验

R43 的双谱核与历史排名保护在 [R44 十单元闭集联测](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-spectral-mix04-s2026092704-r44/report.md)通过独立 P0。K5、P02/P03、MIX04、模型种子 2026092704。末轮旧类 73.612%、新增 61.776%、H 67.081%。相对配对 R42 和 R13 提高 11.166、9.013 个百分点。最差一批新增仍领先 R13 2.872 个百分点。

双谱核互补留出中，加入新类残差使末轮留出旧类提高 3.204 个百分点，本批下降 0.226 个百分点。旧类累计损失 7.904 个百分点，距 5 个百分点尚差 2.904 个百分点。五台接收机中有三台单独超过 8 个百分点，报告保留逐机差异。十个单元的 H 增益与完整基准均分分开计算。

### 同一 R43 方法在两组原观测上的表现

每行均为 P02、P03 的五台接收机，共十个单元。P0 按单元等权判定。每行自己匹配 R42 与 R13。两行有物理采集来源重合，且模型种子与信道同时变化。各差值为百分点，其余为百分数。表中最差本批相对 R13。

|任务|种子|R43 角色|旧类|新增|H|对 R42|对 R13|最差本批|旧类损失|旧类保持|历史保持|留出域增益|本批域差|P0|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|[MIX04](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-spectral-mix04-s2026092704-r44/report.md)|2026092704|主版|73.612|61.776|67.081|11.166|9.013|2.872|7.904|95.120|96.694|3.204|-0.226|通过|
|[MIX05](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-guard-mix05-s2026092702-r47/report.md)|2026092702|配对对照|71.838|59.530|65.042|7.758|7.489|1.896|7.658|95.332|96.542|3.904|0.322|通过|

R43 各场景末轮 H（%）只取 axis=scene。最弱的低仰角城区仍低于 53%。

|面板|高仰角郊区|中仰角郊区|低仰角郊区|高仰角城区|中仰角城区|低仰角城区|
|---|---:|---:|---:|---:|---:|---:|
|[MIX04](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-spectral-mix04-s2026092704-r44/results/slices.csv)|81.010|79.382|76.301|77.047|69.598|52.339|
|[MIX05](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-guard-mix05-s2026092702-r47/results/slices.csv)|78.977|77.800|74.789|75.515|67.656|49.656|

在两个面板上，固定双谱核分类读出，仅增加新设备类内残差后，末轮各 20 折留出旧类增益全部为正。R43 的端到端 H 增益还包含判别器、历史排名保持与到达决策。旧类损失超过 5 个百分点的差距分别为 2.904、2.658 个百分点。两面板中分别只有 7、5 个单元单独达到旧类损失 8 个百分点的上限要求。

MIX05 的预登记主版是 [R46 一致性保护](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-guard-mix05-s2026092702-r47/comparison.html)。相对同面板 R43，它在十个单元都提高了旧类召回，同时在十个单元都降低了累计新增召回。旧类损失降至 5.823 个百分点，首批相对 R13 降低 1.767 个百分点，未通过 P0。末轮原旧多对 1,749 条、累计新增少对 3,006 条，合计少对 1,257 条。R43 保持为已经过独立复验的方案，R42 仍为正式基准。

## 每类支持预算和身份到达顺序

[R45 报告](../automation_reports/CV-SincNet/20261226-phase2-scalr-budget-order-mix03-s2026092701-r45/report.md) · [曲线、分批遗忘和实际成本](../automation_reports/CV-SincNet/20261226-phase2-scalr-budget-order-mix03-s2026092701-r45/comparison.html) · [按设备查看](../automation_reports/CV-SincNet/20261226-phase2-scalr-budget-order-mix03-s2026092701-r45/results/devices.csv)

P01/MIX03 开发面板，两接收机等权。每个 K 使用各自独立的官方划分。正序按 2、3、5、10 类进入，逆序在末轮完整支持上回放。分数用百分数，差值和损失用百分点。

|K|N2 H|N5 H|N10 H|N20 H|末轮对 R42|逆序减正序|末轮旧类|末轮新增|宏 F1|最弱类|旧类损失|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|28.577|33.822|37.026|37.261|+4.373|+0.462|44.750|31.973|32.548|1.817|14.778|
|5|69.322|70.388|71.601|69.248|+9.540|-0.762|73.249|65.663|66.783|28.030|5.883|
|10|73.179|75.346|76.994|75.375|+12.008|-0.599|80.502|70.867|74.351|36.162|3.183|
|20|77.380|78.983|79.699|78.700|+5.655|-0.569|83.844|74.155|77.671|47.461|1.649|

K1 为单样本条件岭和投影核组合。K5 使用 R43。K10、K20 分别按每类两组、四组互斥的五条记录平均全类得分。K5 的原到达顺序另在 R43 对照。不同 K 的支持与查询补集同时改变。

## 各轮预登记主版的原观测复验

复验按面板分别判定。各面板接收机、任务或模型种子不同，部分物理记录重合。表内增益只相对同一行的匹配对照计算，跨行比较仅供描述。分数与保持率用百分数，差值和损失用百分点。

|复验|主版|单元|H|对 R42|对 R13|旧类损失|原旧最低保持|历史新增最低保持|最差本批差|留出旧类差|本批域差|P0|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|[R33](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r33/report.md)|[R31](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r33/comparison.html)|2|62.463|+10.391|+9.168|6.585|95.912|93.901|-1.095|+3.184|+1.458|未过本批|
|[R35](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-quantile-mix07-s2026092703-r35/report.md)|[R34](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-quantile-mix07-s2026092703-r35/comparison.html)|4|67.618|+7.941|+7.432|8.705|94.816|93.283|+3.196|+3.361|+1.209|未过损失、原旧保持|
|[R37](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-survival-mix08-s2026092702-r37/report.md)|[R36](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-survival-mix08-s2026092702-r37/comparison.html)|4|66.067|+8.223|+7.355|7.723|95.322|93.931|-3.265|+4.290|+1.509|未过本批|
|[R39](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-relative-mix01-s2026092702-r39/report.md)|[R38](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-relative-mix01-s2026092702-r39/comparison.html)|10|65.462|+6.977|+6.972|6.294|96.863|95.842|-4.265|+3.664|+1.497|未过本批|
|[R41](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-modulate-mix02-s2026092703-r41/report.md)|[R40](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-modulate-mix02-s2026092703-r41/comparison.html)|10|65.613|+8.257|+7.794|8.091|95.842|94.890|-1.314|+3.575|+1.519|未过本批、损失|
|[R44](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-spectral-mix04-s2026092704-r44/report.md)|[R43](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-spectral-mix04-s2026092704-r44/comparison.html)|10|67.081|+11.166|+9.013|7.904|95.120|96.694|+2.872|+3.204|-0.226|通过|
|[R47](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-guard-mix05-s2026092702-r47/report.md)|[R46](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-guard-mix05-s2026092702-r47/comparison.html)|10|64.853|+7.568|+7.299|5.823|96.646|97.247|-1.767|+3.904|+0.322|未过本批|
|[R49](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-subband-mix06-s2026092703-r49/report.md)|[R48](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-subband-mix06-s2026092703-r49/comparison.html)|10|69.402|+12.544|+11.086|6.434|96.131|96.750|+4.548|+1.821|+0.141|通过|
|[R51](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirmwitness-mix07-s2026092704-r51/report.md)|[R50](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirmwitness-mix07-s2026092704-r51/comparison.html)|10|70.513|+12.901|+12.163|7.905|95.217|95.860|+8.605|+2.549|+0.444|通过|
|[R53](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-cycle-mix08-s2026092703-r53/report.md)|[R52](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-cycle-mix08-s2026092703-r53/comparison.html)|10|71.567|+14.631|+13.729|8.400|95.067|94.416|+15.091|+1.541|+1.294|未过损失|
|[R55](../automation_reports/CV-SincNet/20261226-phase2-scalr-coherent-mix08-s2026092703-r55/report.md)|[R54](../automation_reports/CV-SincNet/20261226-phase2-scalr-coherent-mix08-s2026092703-r55/comparison.html)|10|74.147|+17.211|+16.309|5.213|97.486|95.165|+17.990|+1.580|+0.747|通过|
|[R56](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-coherent-mix01-s2026092704-r56/report.md)|[R54](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-coherent-mix01-s2026092704-r56/comparison.html)|10|74.257|+16.044|+15.667|3.927|97.989|97.105|+14.708|+1.362|+0.612|通过|
|[R58](../automation_reports/CV-SincNet/20261226-phase2-scalr-endorse-mix08-s2026092703-r58/report.md)|[R57](../automation_reports/CV-SincNet/20261226-phase2-scalr-endorse-mix08-s2026092703-r58/comparison.html)|10|73.945|+17.009|+16.108|4.955|97.581|95.318|+16.670|+1.580|+0.747|通过|
|[R59](../automation_reports/CV-SincNet/20261226-phase2-scalr-endorse-mix01-s2026092704-r59/report.md)|[R57](../automation_reports/CV-SincNet/20261226-phase2-scalr-endorse-mix01-s2026092704-r59/comparison.html)|10|74.000|+15.787|+15.409|3.749|98.078|97.228|+13.413|+1.362|+0.612|通过|
|[R61](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix08-s2026092703-r61/report.md)|[R60](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix08-s2026092703-r61/comparison.html)|10|75.047|+18.111|+17.209|7.876|96.447|94.074|+17.306|-0.243|+0.033|通过|
|[R62](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix01-s2026092704-r62/report.md)|[R60](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix01-s2026092704-r62/comparison.html)|10|75.631|+17.418|+17.040|6.495|96.982|96.141|+14.013|+0.302|+0.182|通过|
|[R63](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix02-s2026092702-r63/report.md)|[R60](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix02-s2026092702-r63/comparison.html)|10|75.001|+17.041|+17.144|6.696|96.738|94.548|+11.778|+0.272|-0.107|通过|
|[R65](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix08-s2026092703-r65/report.md)|[R64](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix08-s2026092703-r65/comparison.html)|10|75.186|+18.250|+17.348|7.165|96.827|94.197|+16.701|-0.243|+0.033|通过|
|[R66](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix01-s2026092704-r66/report.md)|[R64](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix01-s2026092704-r66/comparison.html)|10|75.773|+17.560|+17.183|5.734|97.315|96.270|+13.395|+0.302|+0.182|通过|
|[R67](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix02-s2026092702-r67/report.md)|[R64](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix02-s2026092702-r67/comparison.html)|10|75.128|+17.168|+17.271|5.952|97.140|94.752|+11.152|+0.272|-0.107|通过|
|[R69](../automation_reports/CV-SincNet/20261227-phase2-scalr-quorum-mix02-s2026092702-r69/report.md)|[R68](../automation_reports/CV-SincNet/20261227-phase2-scalr-quorum-mix02-s2026092702-r69/comparison.html)|10|75.093|+17.133|+17.236|5.559|97.363|94.766|+11.072|+0.272|-0.107|通过|
|[R71](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix02-s2026092702-r71/report.md)|[R70](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix02-s2026092702-r71/comparison.html)|10|75.284|+17.324|+17.427|5.308|95.002|94.810|+11.620|+4.730|+4.853|通过|
|[R75](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix02-s2026092702-r75/report.md)|[R74](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix02-s2026092702-r75/comparison.html)|10|75.327|+17.367|+17.470|5.337|94.982|94.855|+11.772|+4.730|+4.853|未过原旧保持|
|[R73](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix02-s2026092702-r73/report.md)|[R72](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix02-s2026092702-r73/comparison.html)|10|75.298|+17.338|+17.441|5.429|94.475|94.771|+11.632|+4.730|+4.853|未过原旧保持|

最后两列为等分类预算的身份留出消融。R70 重做相位残差模板与尺度的身份排除。R60 起使用身份排除后的共享周期估计，R64 沿用相同映射消融。R55 和 R56 用多延迟相位与乘积核，R58 和 R59 复用各自对应的同核留出对照，R53 使用局部频带与延迟相位，R51 使用高阶局部频带，R49 使用局部频带投影，R44 和 R47 使用邻频相位和局部谱幅度，R33 至 R41 使用时域和全谱幅度。旧类对照只使用未被留出的旧身份估计扰动，联合对照另加入新身份。各折的分类拟合仍使用全部在册支持。

## 原观测与历史开发结果

开发实验均已完成独立评分。WiSig Full P01/MIX03，接收机 1-1、14-7，模型种子 2026092701，每台每类 5 条注册支持。两台接收机在 26 类阶段共 52,697 条查询。历史双路径实验的两条路径使用同一批记录。每个单元先算身份宏召回及其调和均值 H，两台等权汇总。各轮查询有重叠。

表中 H、召回、保持率用百分数表示，损失及差值单位为百分点。保持率列取各相邻阶段均值中的最小值。按预先声明的主版汇总，具体处理路径、阶段、消融、逐设备与逐场景结果可从报告进入。

|版本|方法|输入|旧类|新类|H|对 R42|对 R13|旧类损失|旧类最低保持|历史新增最低保持|最差本批差|P0|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|[R18](../automation_reports/CV-SincNet/20261226-phase2-scalr-shared-mix03-s2026092701-r18/report.md)|[类内残差与历史分差](../automation_reports/CV-SincNet/20261226-phase2-scalr-shared-mix03-s2026092701-r18/comparison.html)|原观测|59.15|53.03|55.911|-3.797|-3.991|13.481|90.293|89.051|-2.985|未通过|
|[R19](../automation_reports/CV-SincNet/20261226-phase2-scalr-transfer-mix03-s2026092701-r19/report.md)|[身份方向保护与校准](../automation_reports/CV-SincNet/20261226-phase2-scalr-transfer-mix03-s2026092701-r19/comparison.html)|原观测|61.66|54.58|57.901|-1.807|-2.000|13.437|85.805|87.726|-0.289|未通过|
|[R20](../automation_reports/CV-SincNet/20261226-phase2-scalr-local-mix03-s2026092701-r20/report.md)|[多分支局部判别](../automation_reports/CV-SincNet/20261226-phase2-scalr-local-mix03-s2026092701-r20/comparison.html)|原观测|67.76|54.94|60.671|+0.963|+0.769|3.758|91.889|89.747|-0.255|未通过|
|[R22](../automation_reports/CV-SincNet/20261226-phase2-scalr-cohort-mix03-s2026092701-r22/report.md)|[分批双向代价](../automation_reports/CV-SincNet/20261226-phase2-scalr-cohort-mix03-s2026092701-r22/comparison.html)|原观测|68.12|54.54|60.560|+0.852|+0.658|3.399|93.471|89.731|-2.956|未通过|
|[R23](../automation_reports/CV-SincNet/20261226-phase2-scalr-resample-mix03-s2026092701-r23/report.md)|[逐条删样本可靠性](../automation_reports/CV-SincNet/20261226-phase2-scalr-resample-mix03-s2026092701-r23/comparison.html)|原观测|67.14|56.19|61.170|+1.462|+1.268|4.379|91.306|90.224|+0.295|未通过|
|[R24](../automation_reports/CV-SincNet/20261226-phase2-scalr-admission-mix03-s2026092701-r24/report.md)|[统一初始判别与准入](../automation_reports/CV-SincNet/20261226-phase2-scalr-admission-mix03-s2026092701-r24/comparison.html)|原观测|68.01|55.18|60.920|+1.212|+1.019|5.986|93.464|91.826|-1.800|未通过|
|[R25](../automation_reports/CV-SincNet/20261226-phase2-scalr-pressure-mix03-s2026092701-r25/report.md)|[双向误判修正](../automation_reports/CV-SincNet/20261226-phase2-scalr-pressure-mix03-s2026092701-r25/comparison.html)|原观测|66.62|56.54|61.162|+1.454|+1.260|4.897|91.234|89.573|+0.510|未通过|
|[R27](../automation_reports/CV-SincNet/20261226-phase2-scalr-quality-mix03-s2026092701-r27/report.md)|[类内可靠性与加权协方差](../automation_reports/CV-SincNet/20261226-phase2-scalr-quality-mix03-s2026092701-r27/comparison.html)|原观测|66.59|56.50|61.122|+1.414|+1.220|4.934|91.248|89.541|+0.505|未通过|
|[R28](../automation_reports/CV-SincNet/20261226-phase2-scalr-wave-mix03-s2026092701-r28/report.md)|[波形投影与共享白化](../automation_reports/CV-SincNet/20261226-phase2-scalr-wave-mix03-s2026092701-r28/comparison.html)|原观测|68.81|61.59|64.996|+5.288|+5.095|2.710|91.514|89.643|+3.358|未通过|
|[R30](../automation_reports/CV-SincNet/20261226-phase2-scalr-frontier-mix03-s2026092701-r30/report.md)|[原观测保持与接纳联合约束](../automation_reports/CV-SincNet/20261226-phase2-scalr-frontier-mix03-s2026092701-r30/comparison.html)|原观测|70.15|63.64|66.739|+7.031|+6.837|1.366|93.017|89.052|+6.191|未通过|
|[R31](../automation_reports/CV-SincNet/20261226-phase2-scalr-prefix-mix03-s2026092701-r31/report.md)|[历史身份排名保持](../automation_reports/CV-SincNet/20261226-phase2-scalr-prefix-mix03-s2026092701-r31/comparison.html)|原观测|73.59|62.76|67.747|+8.038|+7.845|5.539|96.993|96.522|+1.844|通过|
|[R34](../automation_reports/CV-SincNet/20261226-phase2-scalr-quantile-mix03-s2026092701-r34/report.md)|[按身份组估计保持与接纳分差](../automation_reports/CV-SincNet/20261226-phase2-scalr-quantile-mix03-s2026092701-r34/comparison.html)|原观测|71.89|64.39|67.925|+8.217|+8.024|7.245|96.363|93.441|+3.984|通过|
|[R36](../automation_reports/CV-SincNet/20261226-phase2-scalr-survival-mix03-s2026092701-r36/report.md)|[按新增数量分配旧类风险](../automation_reports/CV-SincNet/20261226-phase2-scalr-survival-mix03-s2026092701-r36/comparison.html)|原观测|72.68|63.83|67.947|+8.239|+8.045|6.456|96.275|94.004|+1.385|通过|
|[R38](../automation_reports/CV-SincNet/20261226-phase2-scalr-relative-mix03-s2026092701-r38/report.md)|[候选相对置信度](../automation_reports/CV-SincNet/20261226-phase2-scalr-relative-mix03-s2026092701-r38/comparison.html)|原观测|72.84|62.99|67.553|+7.845|+7.652|6.291|96.231|95.815|+0.673|通过|
|[R40](../automation_reports/CV-SincNet/20261226-phase2-scalr-modulate-mix03-s2026092701-r40/report.md)|[有界历史置信度调制](../automation_reports/CV-SincNet/20261226-phase2-scalr-modulate-mix03-s2026092701-r40/comparison.html)|原观测|71.63|64.57|67.913|+8.205|+8.011|7.506|95.828|94.367|+4.097|通过|
|[R43](../automation_reports/CV-SincNet/20261226-phase2-scalr-spectral-mix03-s2026092701-r43/report.md)|[邻频相位与局部幅度](../automation_reports/CV-SincNet/20261226-phase2-scalr-spectral-mix03-s2026092701-r43/comparison.html)|原观测|73.30|66.02|69.470|+9.762|+9.568|5.829|96.900|96.258|+6.818|通过|
|[R46](../automation_reports/CV-SincNet/20261226-phase2-scalr-guard-mix03-s2026092701-r46/report.md)|[历史首选一致性保护](../automation_reports/CV-SincNet/20261226-phase2-scalr-guard-mix03-s2026092701-r46/comparison.html)|原观测|74.74|65.01|69.525|+9.817|+9.623|4.397|97.203|96.887|+3.928|通过|
|[R48](../automation_reports/CV-SincNet/20261226-phase2-scalr-subband-mix03-s2026092701-r48/report.md)|[局部频带投影与稳定准入](../automation_reports/CV-SincNet/20261226-phase2-scalr-subband-mix03-s2026092701-r48/comparison.html)|原观测|75.98|68.04|71.789|+12.081|+11.887|4.827|97.481|95.741|+7.267|通过|
|[R50](../automation_reports/CV-SincNet/20261226-phase2-scalr-witness-mix03-s2026092701-r50/report.md)|[高阶投影与双向核对](../automation_reports/CV-SincNet/20261226-phase2-scalr-witness-mix03-s2026092701-r50/comparison.html)|原观测|75.28|71.84|73.515|+13.807|+13.613|5.531|96.619|94.327|+12.033|通过|
|[R52](../automation_reports/CV-SincNet/20261226-phase2-scalr-cycle-mix03-s2026092701-r52/report.md)|[延迟相位与旧类核对](../automation_reports/CV-SincNet/20261226-phase2-scalr-cycle-mix03-s2026092701-r52/comparison.html)|原观测|75.65|71.82|73.677|+13.969|+13.776|5.157|97.310|93.773|+12.844|通过|
|[R54](../automation_reports/CV-SincNet/20261226-phase2-scalr-coherent-mix03-s2026092701-r54/report.md)|[多延迟联合判别](../automation_reports/CV-SincNet/20261226-phase2-scalr-coherent-mix03-s2026092701-r54/comparison.html)|原观测|77.55|74.73|76.105|+16.397|+16.203|3.262|97.937|94.489|+17.337|通过|
|[R57](../automation_reports/CV-SincNet/20261226-phase2-scalr-endorse-mix03-s2026092701-r57/report.md)|[旧类双重核对](../automation_reports/CV-SincNet/20261226-phase2-scalr-endorse-mix03-s2026092701-r57/comparison.html)|原观测|77.70|74.23|75.916|+16.208|+16.014|3.109|98.014|94.483|+16.801|通过|
|[R60](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix03-s2026092701-r60/report.md)|[支持盲估周期](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix03-s2026092701-r60/comparison.html)|原观测|80.84|75.03|77.802|+18.094|+17.900|4.946|97.351|93.804|+17.525|通过|
|[R64](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix03-s2026092701-r64/report.md)|[初始判断变化保护](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix03-s2026092701-r64/comparison.html)|原观测|81.64|74.60|77.934|+18.225|+18.032|4.147|97.670|93.902|+16.996|通过|
|[R68](../automation_reports/CV-SincNet/20261227-phase2-scalr-quorum-mix03-s2026092701-r68/report.md)|[近邻重排与三路核对](../automation_reports/CV-SincNet/20261227-phase2-scalr-quorum-mix03-s2026092701-r68/comparison.html)|原观测|82.00|74.41|77.989|+18.281|+18.088|3.787|97.822|93.907|+16.848|通过|
|[R70](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix03-s2026092701-r70/report.md)|[共享相位残差与旧类纠错](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix03-s2026092701-r70/comparison.html)|原观测|82.86|74.56|78.440|+18.732|+18.538|2.921|96.684|93.892|+16.512|通过|
|[R72](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix03-s2026092701-r72/report.md)|[双映射融合与原型距离](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix03-s2026092701-r72/comparison.html)|原观测|82.76|74.61|78.422|+18.714|+18.520|3.024|96.041|93.814|+16.518|通过|
|[R74](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix03-s2026092701-r74/report.md)|[四视图原型与分组竞争](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix03-s2026092701-r74/comparison.html)|原观测|82.77|74.69|78.476|+18.768|+18.574|3.012|96.694|93.944|+16.606|通过|
|[R18](../automation_reports/CV-SincNet/20261226-phase2-scalr-shared-mix03-s2026092701-r18/report.md)|[类内残差与历史分差](../automation_reports/CV-SincNet/20261226-phase2-scalr-shared-mix03-s2026092701-r18/comparison.html)|DURA|74.56|60.27|66.641|+0.106|-4.276|8.374|95.359|90.166|-5.012|未通过|
|[R19](../automation_reports/CV-SincNet/20261226-phase2-scalr-transfer-mix03-s2026092701-r19/report.md)|[身份方向保护与校准](../automation_reports/CV-SincNet/20261226-phase2-scalr-transfer-mix03-s2026092701-r19/comparison.html)|DURA|75.12|61.42|67.574|+1.039|-3.343|9.393|94.280|88.802|-2.024|未通过|
|[R20](../automation_reports/CV-SincNet/20261226-phase2-scalr-local-mix03-s2026092701-r20/report.md)|[多分支局部判别](../automation_reports/CV-SincNet/20261226-phase2-scalr-local-mix03-s2026092701-r20/comparison.html)|DURA|80.80|64.08|71.448|+4.913|+0.530|3.815|95.709|91.695|-1.339|未通过|
|[R22](../automation_reports/CV-SincNet/20261226-phase2-scalr-cohort-mix03-s2026092701-r22/report.md)|[分批双向代价](../automation_reports/CV-SincNet/20261226-phase2-scalr-cohort-mix03-s2026092701-r22/comparison.html)|DURA|80.74|64.02|71.387|+4.852|+0.470|3.876|95.943|90.149|-1.665|未通过|
|[R23](../automation_reports/CV-SincNet/20261226-phase2-scalr-resample-mix03-s2026092701-r23/report.md)|[逐条删样本可靠性](../automation_reports/CV-SincNet/20261226-phase2-scalr-resample-mix03-s2026092701-r23/comparison.html)|DURA|80.29|65.19|71.933|+5.398|+1.016|4.320|95.524|91.317|-0.654|未通过|
|[R24](../automation_reports/CV-SincNet/20261226-phase2-scalr-admission-mix03-s2026092701-r24/report.md)|[统一初始判别与准入](../automation_reports/CV-SincNet/20261226-phase2-scalr-admission-mix03-s2026092701-r24/comparison.html)|DURA|80.80|64.18|71.521|+4.986|+0.604|4.834|96.640|93.573|-3.739|未通过|
|[R25](../automation_reports/CV-SincNet/20261226-phase2-scalr-pressure-mix03-s2026092701-r25/report.md)|[双向误判修正](../automation_reports/CV-SincNet/20261226-phase2-scalr-pressure-mix03-s2026092701-r25/comparison.html)|DURA|80.09|65.36|71.948|+5.413|+1.030|4.519|95.613|90.548|-0.310|通过|
|[R27](../automation_reports/CV-SincNet/20261226-phase2-scalr-quality-mix03-s2026092701-r27/report.md)|[类内可靠性与加权协方差](../automation_reports/CV-SincNet/20261226-phase2-scalr-quality-mix03-s2026092701-r27/comparison.html)|DURA|80.07|65.31|71.913|+5.378|+0.996|4.541|95.637|90.471|-0.310|通过|
|[R28](../automation_reports/CV-SincNet/20261226-phase2-scalr-wave-mix03-s2026092701-r28/report.md)|[波形投影与共享白化](../automation_reports/CV-SincNet/20261226-phase2-scalr-wave-mix03-s2026092701-r28/comparison.html)|DURA|80.50|67.22|73.231|+6.696|+2.314|4.109|95.419|90.823|+0.909|通过|

## 原观测独立复验

[R33 报告](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r33/report.md) · [分池查看](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r33/comparison.html)

R31 原版，P02 和 P03 的 MIX06，2-1 接收机，模型 2026092704。两个物理池共用一台接收机，末轮合计 52,609 条。末轮两单元等权 H 62.463%，比同单元 R42、R13 和 R28 分别变化 +10.391、+9.168、+3.387 个百分点。B 到末轮旧类损失 6.585 个百分点。旧类和历史新增最低保持为 95.912% 和 93.901%，最差本批相对 R13 -1.095 个百分点。独立 P0 未通过。

两折波形度量消融中，联合估计较仅旧类估计的留出旧类变化为 +3.184 个百分点，本批变化为 +1.458 个百分点。

### 分组约束的独立复验

[R35 报告](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-quantile-mix07-s2026092703-r35/report.md) · [逐单元视图](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-quantile-mix07-s2026092703-r35/comparison.html)

R34 原版。P02 与 P03 的 MIX07，20-1 和 7-14，模型 2026092703。末轮四单元共 105,744 条受扰原观测。H 为 67.618%，相对 R42、R13、R31 分别变化 +7.941、+7.432、+0.373 个百分点。旧类损失 8.705 个百分点，原旧与历史新增最低保持分别为 94.816% 和 93.283%，最差本批相对 R13 +3.196 个百分点。按预登记未通过独立 P0。

固定波形度量读出的留出旧类增益为 +3.361 个百分点，本批变化 +1.209 个百分点。

### 累计预算独立复验

[R37 报告](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-survival-mix08-s2026092702-r37/report.md) · [逐单元对比](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-survival-mix08-s2026092702-r37/comparison.html)

R36 原版。P02/P03 的 MIX08，7-7、8-8，模型种子 2026092702。末轮共 104,311 条受扰原观测。H 66.067%，相对 R42、R13、R34 分别变化 +8.223、+7.355、+0.121 个百分点。旧类损失 7.723 个百分点，原旧和历史新增最低保持 95.322%、93.931%，最弱本批相对 R13 -3.265 个百分点。独立 P0 未通过。

波形消融中，加入新类的域信息使留出旧类和本批分别变化 +4.290、+1.509 个百分点。

### 全部开发外接收机的原观测复验

[R39 结果与成本](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-relative-mix01-s2026092702-r39/report.md) · [逐单元对比](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-relative-mix01-s2026092702-r39/comparison.html)

R38 固定原版。P02 和 P03 的 MIX01，2-1、20-1、7-14、7-7、8-8，模型 2026092702。末轮 262,664 条。十单元等权 H 65.462%，比原 R42、R13 与 R31 分别变化 +6.977、+6.972、-0.181 个百分点。旧类累计损失 6.294 个百分点，旧类与历史新增最低保持 96.863%、95.842%，最弱本批相对 R13 -4.265 个百分点。独立 P0 未通过。

互补留出度量中，联合估计使留出旧类和本批分别变化 +3.664 与 +1.497 个百分点。

### 历史保护调制的十单元复验

[R41 报告](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-modulate-mix02-s2026092703-r41/report.md) · [分接收机比较](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-modulate-mix02-s2026092703-r41/comparison.html)

R40 固定原版。P02 和 P03 的 MIX02，2-1、20-1、7-14、7-7、8-8，模型种子 2026092703。十单元末轮共 262,664 条。平均 H 65.613%，比 R42、R13、R31 分别变化 +8.257、+7.794、+0.345 个百分点。旧类损失 8.091 个百分点，最低保持为原旧 95.842%、历史新增 94.890%。本批相对 R13 最差 -1.314 个百分点。独立 P0 未通过。

波形度量互补留出旧类和本批分别变化 +3.575 和 +1.519 个百分点。

## 历史双侧恢复独立复验

[R26 报告](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-mix04-s2026092702-r26/report.md) · [独立单元对比](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-mix04-s2026092702-r26/comparison.html)

双侧 DURA 路径按 R25 原假设冻结。P02、P03 各使用 MIX04 的 20-1 与 7-14，模型种子 2026092702，各自从 30 条旧类支持开始。四个单元的 26 类查询共 105,744 条。

末轮 H 71.069%，相对 R42 +0.739 个百分点，相对 R13 +1.322 个百分点。旧类损失 5.373 个百分点。旧类、历史新类最低保持率 95.208%、92.663%，最差本批较 R13 +0.202 个百分点。本次独立复验未通过 P0。独立六分支留出度量中，加入新类残差后，留出旧类和本批分别变化 +1.857 和 +0.487 个百分点。

### R28 波形核独立复验

[R29 报告](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-wave-mix05-s2026092703-r29/report.md) · [逐单元对比](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-wave-mix05-s2026092703-r29/comparison.html)

双侧 DURA，P02 与 P03 的 MIX05，接收机 7-7、8-8，种子 2026092703。末轮 104,311 条。四单元等权 H 70.619%，较原 R42、R13 和 R25 分别变化 +3.116、+2.466、+1.568 个百分点。旧类损失 7.928 个百分点。旧类与历史新增最低保持为 93.429% 和 90.160%，最差本批相对 R13 +0.941 个百分点。按预登记未通过独立 P0。

只看波形度量的两折留出消融，联合估计较仅旧类估计的旧类与本批变化为 -0.129、+0.698 个百分点。

## 跨身份域信息验证

以下为分类预算相同的专用消融。两折互补留出旧类，仅在评分时分别检查未参与度量估计的身份。增益均为联合估计减去仅旧类估计的百分点差。R22 至 R25 及 R27 引用 R20 的度量对照。R28 只在两个波形投影核上估计共享度量，R30、R31、R34、R36、R38、R40 使用其原观测对照。R43 起的谱核消融仅有原观测结果，R46 复用 R43 的原始留出实验。R48、R50 和 R52 分别使用原子带、高阶子带、子带与延迟相位联合核。

|估计方法|原观测留出旧类|原观测本批|DURA 留出旧类|DURA 本批|
|---|---:|---:|---:|---:|
|[R18](../automation_reports/CV-SincNet/20261226-phase2-scalr-shared-mix03-s2026092701-r18/results/heldout.csv)|+0.473|-1.040|+0.754|-1.023|
|[R19](../automation_reports/CV-SincNet/20261226-phase2-scalr-transfer-mix03-s2026092701-r19/results/heldout.csv)|+0.272|-0.632|+0.781|-0.652|
|[R20](../automation_reports/CV-SincNet/20261226-phase2-scalr-local-mix03-s2026092701-r20/results/heldout.csv)|+4.258|-1.066|+1.914|+0.139|
|[R28](../automation_reports/CV-SincNet/20261226-phase2-scalr-wave-mix03-s2026092701-r28/results/heldout.csv)|+3.867|+0.054|+0.166|+0.371|
|[R43](../automation_reports/CV-SincNet/20261226-phase2-scalr-spectral-mix03-s2026092701-r43/results/heldout.csv)|+3.539|-0.774|—|—|
|[R48](../automation_reports/CV-SincNet/20261226-phase2-scalr-subband-mix03-s2026092701-r48/results/heldout.csv)|+1.707|+0.022|—|—|
|[R50](../automation_reports/CV-SincNet/20261226-phase2-scalr-witness-mix03-s2026092701-r50/results/heldout.csv)|+1.974|+0.037|—|—|
|[R52](../automation_reports/CV-SincNet/20261226-phase2-scalr-cycle-mix03-s2026092701-r52/results/heldout.csv)|+1.503|+0.750|—|—|
|[R54](../automation_reports/CV-SincNet/20261226-phase2-scalr-coherent-mix03-s2026092701-r54/results/heldout.csv)|+1.780|+0.425|—|—|
|[R57](../automation_reports/CV-SincNet/20261226-phase2-scalr-endorse-mix03-s2026092701-r57/results/heldout.csv)|+1.780|+0.425|—|—|
|[R60](../automation_reports/CV-SincNet/20261226-phase2-scalr-periodic-mix03-s2026092701-r60/results/heldout.csv)|+0.492|+0.934|—|—|
|[R64](../automation_reports/CV-SincNet/20261226-phase2-scalr-revision-mix03-s2026092701-r64/results/heldout.csv)|+0.492|+0.934|—|—|
|[R68](../automation_reports/CV-SincNet/20261227-phase2-scalr-quorum-mix03-s2026092701-r68/results/heldout.csv)|+0.492|+0.934|—|—|
|[R70](../automation_reports/CV-SincNet/20261227-phase2-scalr-rephase-mix03-s2026092701-r70/results/heldout.csv)|+4.893|+4.316|—|—|
|[R72](../automation_reports/CV-SincNet/20261227-phase2-scalr-exchange-mix03-s2026092701-r72/results/heldout.csv)|+4.893|+4.316|—|—|
|[R74](../automation_reports/CV-SincNet/20261227-phase2-scalr-concord-mix03-s2026092701-r74/results/heldout.csv)|+4.893|+4.316|—|—|

## C0 冷启动

[独立报告](../automation_reports/CV-SincNet/20261226-phase2-scalr-cold-mix03-s2026092701-r21/report.md) · [交互比较](../automation_reports/CV-SincNet/20261226-phase2-scalr-cold-mix03-s2026092701-r21/comparison.html)

旧类目标支持始终为零，原 30 条保留记录也从查询排除。新类支持依次累计 25、50、100 条。原观测与 DURA 的主版末轮 H 分别为 42.011% 和 40.906%。该冷启动方案独立计分。

## 支持集机制诊断

[逐接收机五折统计](SCALR_SUPPORT_TRAJECTORIES_20261226.csv)只读取 R20 合法支持状态。每类留一条，剩余四条重建当轮和此前的判别器。末轮进一步在四条内重算删样一致性。数据中 missed_history 和 missed_arrivals 只统计本组首选正确却被另一组拦下的记录。

复算命令为 `python -m tools.scalr_trajectory_diagnostics <R20本地支持目录> <新输出CSV>`。本地目录以 S0Q0 或 S1Q1、接收机、local-20.npz 组织。

[波形支持诊断](SCALR_WAVE_SUPPORT_20261226.csv)使用同一物理记录的 R20 特征和 R28 波形投影状态。按每类留一比较六分支、复数投影、频谱及组合。复算命令为 `python -m tools.scalr_wave_support <local_artifacts目录> <新输出CSV>`。

[首次到达的 24 个支持任务](SCALR_ORDER_SUPPORT_20261226.csv)在 P01、S0Q0 已注册 20 个新增类的支持内，按自然分组、交错与固定置换分别取 4 个互斥的五类子集。同一原观测在多个任务重用，结果只作开发诊断。复算命令为 `python -m tools.scalr_order_diagnostics <local_artifacts目录> <新输出CSV>`。

[双谱核次序回放](SCALR_ORDER_SPECTRAL_20261226.csv)由上述命令的新版生成，新增五种读出。24 个任务中，R40 和 R43 的本批正确数为 383/600、400/600，原正确的 576 个决策分别转错 16、22 次。每个任务只用原观测支持，四条拟合与一条留出。

[一致性保护的支持回放](SCALR_ORDER_GUARD_20261226.csv)使用同一 24 组任务。R46 原正确转错 10 次，本批正确 379/600，R13 为 355/600。相比 R43 提高稳定性的同时降低了新类接纳。

## 数学依据与方法边界

[WiSig](https://arxiv.org/abs/2112.15363)指出接收机和采集日期会影响识别。这里按物理池、接收机和场景单列各单元。多个信道抽样可能使用相同原始记录，统计保持配对。

[R2-D2](https://arxiv.org/abs/1805.08136)在少样本任务中用解析岭分类器并通过求解器反传。[RanPAC](https://arxiv.org/abs/2307.02251)研究冻结模型、随机投影和去相关原型。本线保留冻结 PAMF，用真实注册支持构造相位与幅度投影核，未采用随机扩维或端到端元训练。

[ACIL](https://arxiv.org/abs/2205.14922)分析固定特征下与联合求解一致的递推条件。本线 [R18 原观测](../automation_reports/CV-SincNet/20261226-phase2-scalr-shared-mix03-s2026092701-r18/results/costs.csv)的固定坐标分块求解与联合重算最大误差为 4.22×10⁻¹⁵。R43 重新估计残差度量和历史决策，实测次序影响另列。

若目标特征写成身份均值加共享偏移和类内扰动，只有新增身份时，可将任意向量加到每个身份均值并从共享偏移扣除，观测不变。类内中心化能消去身份均值与平移，因此本线优先估计类内扰动，而不从无锚定的新设备单独推断绝对平移。

设每类物理支持数为 K，群体身份数为 C。在每个身份均值未知时，类内残差的合计自由度为 C(K−1)。K=1 时该量为零。固定坐标下的联合核求解与分块更新可做数值比较。若重估残差白化，则所有已注册身份必须进入新坐标重算。递推保留历史判别会引入次序效应，需与等支持的次序对照分开评估。

## 交付记录

R18 至 R75 共登记 57 次运行，R42 为既有正式基线编号。56 次已完成独立评分。[R32](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r32/report.md) 因第四种子单样本元数据检查误用于多样本，在读取查询前停止。[R33](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r33/report.md) 修复检查后按原矩阵完成。

R41、R43、R44、R46 的报告正文曾把场景 0 至 3 与相同编号的日期合并，已从原始 slices.csv 按 axis=scene 重新汇总。原预测、逐单元汇总、P0 判据和身份留出表均保持。

## 评测范围

P0 要求末轮 H 比 R42 至少高 1 个百分点且高于 R13，每次本批相对 R13 至多低 0.5 个百分点。旧类损失至多 8 个百分点，旧类、历史新增的每次相邻正确保持率分别至少 95%、90%。当前暂停双侧恢复目标，只评测原观测。开发和独立复验分表列出，完整基准另计。各行在独立评分前冻结，评测数据与支持拟合分离。

[统一注册和推理入口](SCALR_REGISTRATION_20261226.md)
