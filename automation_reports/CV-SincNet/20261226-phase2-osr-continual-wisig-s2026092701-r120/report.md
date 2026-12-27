# 方向约束与近邻距离比的扩库更新 · R88 联测

- run_id：`20261226-phase2-osr-continual-wisig-s2026092701-r120`
- group_id：`phase2-osr-continual-wisig`；类别：`cvs`；阶段：`Phase2-OSR-development`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（已核对独立评分、逐条改判和成本）

## 联测结论

主版末轮方向边界改善了低误收区间的排序，但在冻结门限下付出了更多正确提名。与同轮距离比相比，方向分母的额外收益未得到支持。

[跨轮对照](../../../docs/OSR_R88_DEVELOPMENT.html) · [本轮交互](compare.html) · [各场景](results/metrics.csv) · [设备](results/devices.csv) · [改判](results/pairs.csv) · [按设备重采样](results/paired_bootstrap.csv) · [固定组](results/fixed_panel.csv) · [注册风险](results/roles.csv) · [相同误收数](results/matched_counts.csv) · [开闭](results/openings.csv) · [新增提名](results/claims.csv) · [条件排序](results/triage.csv) · [成本](results/status.json) · [候选改判](results/named.csv) · [同名比较](results/claimed_pairs.csv) · [相对 R99 区间](results/reference_bootstrap.csv) · [设备配对 AUROC](results/auroc_paired.csv) · [逐台排除](results/jackknife.csv) · [分数组合限制](results/dominance.csv) · [注册和提名分解](results/nomination_transition.csv) · [提名新旧](results/nominee_age.csv) · [相对同轮对照的 AUROC](results/auroc_ablation.csv) · [误收率 0 至 10% 的积分](results/low_far.csv) · [提名变更与同名重开](results/nominee_switch.csv) · [八种判定的共同错误](results/common_errors.csv) · [单项证据 AUROC](results/physical.csv) · [更换身份提名的上界](results/name_bounds.csv) · [全名拒绝的证据拆分](results/common_offset.csv) · [登记留包的方向分解](results/support_direction.csv) · [方向更新与同名重开](results/plane_update.csv)

|已注册|已知接收|正确接收|未知拒识|开集 H|AUROC|正确损失|R67 H|
|---:|---:|---:|---:|---:|---:|---:|---:|
|6|85.07%|79.51%|52.36%|63.14%|81.88%|7.64 pp|59.16%|
|11|72.92%|62.12%|61.67%|61.89%|75.10%|10.42 pp|54.97%|
|16|66.80%|55.60%|70.10%|62.01%|76.19%|15.62 pp|57.74%|
|26|65.38%|49.36%|76.04%|59.86%|77.54%|15.22 pp|58.33%|

### 各方法的 AUROC

|拒识方法|6 台|11 台|16 台|26 台|
|---|---:|---:|---:|---:|
|quartet|86.79%|78.78%|78.02%|70.05%|
|peak_event|86.79%|79.51%|79.18%|73.49%|
|weighted|84.84%|77.82%|77.54%|71.95%|
|pa_event|83.81%|71.99%|74.95%|76.70%|
|exact_offset|83.87%|72.62%|74.75%|77.31%|
|linear_link|82.17%|74.89%|75.82%|76.59%|
|neighbor_ratio|81.98%|75.05%|76.24%|77.59%|
|plane_margin（主版）|81.88%|75.10%|76.19%|77.54%|

已知和未知分别按设备等权，同分计半。主表统计所有已知，提名正确时的条件 AUROC 另见[条件排序](results/triage.csv)。


末轮比 R67 多接对 14 条，同时多拒掉 60 条正确提名。拦下 68 条已知错认，新增 2 条已知错认。纠回 60 条未知误收，新增 6 条未知误收。三批先拒后接对比例为 24.58%、26.67%、19.58%。末轮近邻拒识 75.00%，最弱未知设备 11-20 拒对 14/48。03/15 与 03/23 的 H 为 61.63% 与 58.09%，低仰角城市为 48.40%。当前为 WiSig RX1-20 单接收机、单种子、固定顺序 5-shot 开发记录。P0 未过，其他接收机、支持预算与独立复验仍待开展。

### 哪些点落在真名一侧

|注册数|登记留包在最近同机球内|登记留包在同机一侧|跨日已知在真名一侧|固定未知的最近设备与 R88 一致|
|---:|---:|---:|---:|---:|
|6|2/30|23/30|218/288|264/480|
|11|3/55|37/55|331/528|264/480|
|16|7/80|58/80|434/768|207/480|
|26|9/130|86/130|592/1248|163/480|

末轮登记留包中，若只比较离锚点最近的一个异机，110/130 条符合相应约束。检查全部异机后为 86/130。单路频带、PAMF、时序前段、时序后段、相位幅度与复响应各为 90、88、43、65、73、69 条。正交变化比例高，保留方向能恢复大量原本落在球外的同机样本。跨日真名一侧的覆盖仍只有 47.44%。方向与距离比对每个候选给出的两个符号完全一致。每条未知都至少有一个非负候选。此处按几何位置统计，最终开集决定另计。

R88 正确提名的 806 条中有 538 条和六路最近设备一致，最终分别接对其中 475 条以及不一致组 141 条。442 条错提名中最近设备给出真名 54 条。480 条未知中两者一致的 163 条有 54 条通过，不一致的 317 条有 61 条通过。强制只接受一致提名将丢弃 141 条原本正确接收的记录。方向与距离比分量在 R88 提名上的单项 AUROC 分别为 65.07%、64.89%，在全库取最大分时为 55.66%、55.87%。

### 更新与真实工作点

三次新增对旧名的 57024 项主版原始响应中，6662、5919、9141 项下降，无一上升。固定未知误收数依次为 178、141、120、115 条。最后一步，375 条同名固定未知中有 14 条重开、17 条关闭，重开中有 2 条原始方向响应下降。末批设备对固定未知的 AUROC 由 55.75% 经只更新库的 63.52% 到新提名下的 71.38%。297 条新增正确提名中，94 条先拒再接对，90 条此前已放行，113 条更新后被拒。

末轮相对 R99，接回 8 条、失去 19 条正确提名。已知错认拦回 2 条、新增 6 条，未知拦回 11 条、新增 5 条。相对 R99 的 AUROC 差 +0.952 个百分点，设备配对 95% 区间 [−0.090，+2.127]，相对近邻比 −0.056 个百分点，区间 [−0.236，+0.095]。误收率 0 至 10% 时的平均正确接收率为 R99 28.11%、近邻比 30.01%、方向边界 30.13%。固定 48 条误收预算附近，方向版的正确接收数在相邻同分块为 467 至 469 条，离 782 条还差至少 313 条。未导出或应用评分侧阈值。

### 不足和下一步

R114 至 R116 与 R67、R99 的八列共同误拒中，主版救回 0/122 条，原本共同接对的 579 条改错 4 条。共同误收 103 条中拦回 3 条，原本共同拒对的 300 条改错 1 条。全名拒绝的已知有 392 条，276 条共用分和最强逐名分均负，任意改名的已知接收上限 68.59%。两日 AUROC 为 80.21%、74.80%，低仰角城市 69.34%。近邻未知拒识距 85% 尚差 10 个百分点，近邻误收至本批 2.08%。下一轮在支持内检验各设备对的同机投影波动，用同维度对照区分方向方差与共同尺度。

### 复现

VERIFIED。独立入口 `experiments.osr.named_plane.Membership`，候选验证主列 plane_margin。原 verify_one 仍独立预判，verify_claim 按指定注册名选择。已核对四阶段 R67 判定位、无提名原版、候选表和绑定列。状态 6199224、11361240、16524456、26846572 字节。末轮支持提取 0.851 秒，拟合 9.947 秒。合成单包中位 347.00 ms、P95 374.51 ms。GPU 峰值预留 1618 MiB。末轮 1728 条决策耗时 10.558 秒，两路特征从同份 practical 观测重新提取，决策耗时只计生成完整验证表，不含前端及后续按名取列。合成单包计时已包含按名取列，不含 R88 计算。

独立评分后从发布目录用同一 Python 和配置路径经标准输入执行 `tools/osr_fixed_panel.py`、`tools/osr_registered_risks.py`、`tools/osr_equal_error_budget.py`、`tools/osr_plane_update.py`、`tools/osr_name_bounds.py`、`tools/osr_common_offset.py`、`tools/osr_residual_errors.py`、`tools/osr_physical_field.py`、`tools/osr_named_diagnostic.py`、`tools/osr_claimed_pairs.py`、`tools/osr_omit_unknown.py`（载入 `tools/osr_equal_error_budget.py` 的 crossing）、`tools/osr_r88_dominance.py`（载入 `tools/osr_dominance.py` 函数）、`tools/osr_auc_pairs.py`（配置后追加 `76 89 91 99`）、`tools/osr_nomination_transition.py`（配置后追加 `89 90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120`）、`tools/osr_nominee_age.py`、`tools/osr_low_far.py`、`tools/osr_nominee_switch.py`。同轮消融的 AUROC 在 `osr_auc_pairs.py` 原命令后追加 `--control-arm neighbor_ratio`。相对 R99 的区间在重采样命令末尾追加 linear_link。方向留包诊断为 `tools/osr_support_direction.py`，参数给出 R119 的已登记状态目录 `r119/osr`。成对重采样 20000 次用 `tools/osr_growth_bootstrap.py <结果目录> plane_margin`，种子 20261227。核对 288 项单轮选择和 20592 项跨轮选择。

## 事前登记

本轮回到全 practical，固定用户指定的 R88 主方法。已查 SCALR r94 预算矩阵、REC 第 46 轮与 OSR r119，本轮沿用原版 `7b9fa1594d96b9d6394f2f081669e4c3a7d52959`，复用 [R88 联测](../20261227-phase2-osr-clean-r88-wisig-s2026092701-r01/report.md)中 practical 侧四个阶段的冻结身份提名。S0Q0 不经 DURA。OSR 仍独立处理同一份观测的接收和 DURA 特征，单独出分，冻结全名评分表后按设备名和不透明 ID 关联。只对 R88 真实支持的路径计分。

### 从球形覆盖改为按异机方向限制移动

在 [R119](../20261226-phase2-osr-continual-wisig-s2026092701-r119/report.md) 当前登记资料中逐位置留出一包，所有设备均删去该位置。每次选最近的同机支持 a。以 b 表示任一异机支持，q 表示留出的探针。六核等权，dₐ=‖q−a‖²、dᵦ=‖q−b‖²、lₐᵦ=‖a−b‖²。记 p=(dₐ+lₐᵦ−dᵦ)/lₐᵦ=2⟨q−a,b−a⟩/lₐᵦ。以 p 最大者为最强约束。p≤1 表示探针处在同机一侧。末轮仅 9/130 条处在最近同机支持的半径球内，86/130 条处在所有异机分界面同机一侧，其中 77 条落在球外。相对最强约束，位移能量的正交比例 1−p²lₐᵦ/(4dₐ) 中位数为 82.06%。这一统计仅用已登记支持，不读取查询，不把正交分量视为纯噪声。

[近邻开放集分类的距离比方法](https://biostat.ugent.be/files/JCGS%20-%20A%20Nearest%20Neighbor%20Open%20set%20Classifier.pdf)用同类与异类的最近距离比较。第 7 列 neighbor_ratio 对每个设备取 maxₐ minᵦ h((dᵦ−dₐ)/(dᵦ+dₐ))，h(t)=t/√(1+t²)。对最近设备，这是最近同类和异类距离比的单调变换。第 8 列 plane_margin 取 maxₐ minᵦ h((dᵦ−dₐ)/(lₐᵦ+dₐ))。同一锚点处它等于对 (1−p)/(1+dₐ/lₐᵦ) 作单调压缩，既依据分界面方向，也让远处响应趋于零。重合点的零比零记 0。两列符号一致，对旧名只增加异机约束。任意查询必有一个最近设备，跨库最高分非负本身不代表成员身份。

### 控制与判据

第 6 列 R99，后两列分别将新响应在提名与原竞争者处各取一维，当前库按同位置、整台留出重建全部几何量，再用 OAS 拟合 14 维判别。固定原提名代理、全局 R67 和零门限，R88 的实际提名只在冻结后选择名字。检查旧名方向响应是否单调、距离比与方向符号、登记留包及跨日真名一侧比例、固定未知重开、全名误拒、八种既有判定的共同错误。报告各阶段 C、A、R、损失、H、AUROC、条件 AUROC、低误收区间、两日和六场景，以 20000 次设备配对重采样比较 R99 及距离比。查询仅用于冻结预测及独立评分，不回流拟合、选权或定门限。四阶段整体及六个主要场景均满足同点 C、R ≥90% 且正确损失 ≤2 个百分点才扩验。

### 运行约定

仅在已曝光 WiSig RX1-20，沿用 r02 的 p2_min_v1、VALIDATED_ONCE 及原四个 split，K=5，03/08 依次注册 6、11、16、26 台，03/15 和 03/23 共 1728 条查询，全部一条记录一份 practical。PAMF 三视图种子 2026092701、DURA R69、C8 与 r47 的 4448 字节参数表冻结，历史源端选择及物理角色沿用核准的同一 F0。无新增地面原始 IQ、逐条源特征或源拟合。对同一份 practical 注册观测重新提取原始与 DURA 特征。查询从原冻结 practical 接收 IQ 重新提取双路特征，同一份查询特征按注册前缀逐条验证，无跨查询归一化或自适应。无跨查询统计，四阶段全名表冻结后关联 R88 提名，独立评分进程核对绑定后才使用真值。

OSR 为唯一执行方。提交 `a5b1a5ef3472982e5db9262afe6ba5e1a9328f08`，N607 CVS-RFFI Python 3.10.19、NumPy 2.2.5，前端 FP32 TF32off，估计 FP64。CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase2-osr-continual-wisig-s2026092701-r120-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261226-phase2-osr-continual-wisig-s2026092701-r120`。N607 GPU 0、1 优先，0–7 共享预约，4096 MiB 加 3072 MiB 余量，保护在跑任务。10 项针对性测试与本候选的独立 P0/P1 检查通过。真实权重无查询检查在预测进程首步。角色、版本、目录冲突、非有限结果或系统错误时停止本行。预期四份状态和预测、288 行分组指标、逐设备明细及配对改判。

```sh
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:code /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.osr.launch configs/osr_named_plane.json
```

## 发布和执行

VERIFIED。发布包 737127 字节，两端 SHA256 一致，e0c35f436004bb358e68561648750f61a8bbde8172d7440fb3a3fea36ac3a284。远端目录和编译已核实。

VERIFIED。控制器 3207107，子进程 3207119，GPU 0 启动空闲 17490 MiB，预留 4096 MiB。实际命令和工作目录一致，日志从 282 增至 761 字节，真实权重无查询检查通过。
