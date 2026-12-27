# 七路登记中心的整库投影 · R88 联测

- run_id：`20261226-phase2-osr-continual-wisig-s2026092701-r111`
- group_id：`phase2-osr-continual-wisig`；类别：`cvs`；阶段：`Phase2-OSR-development`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（已核对独立评分、逐条改判和成本）

## 联测结论

整库投影让错误提名的已知设备更容易匹配，也让未知得到近似的拟合。末轮全体 AUROC 76.55%，比最近中心版低 0.16 个百分点。相比 R99 多接对 2 条，同时多误收 2 条未知。

[跨轮对照](../../../docs/OSR_R88_DEVELOPMENT.html) · [本轮交互](compare.html) · [各场景](results/metrics.csv) · [设备](results/devices.csv) · [改判](results/pairs.csv) · [按设备重采样](results/paired_bootstrap.csv) · [固定组](results/fixed_panel.csv) · [注册风险](results/roles.csv) · [相同误收数](results/matched_counts.csv) · [开闭](results/openings.csv) · [新增提名](results/claims.csv) · [条件排序](results/triage.csv) · [成本](results/status.json) · [候选改判](results/named.csv) · [同名比较](results/claimed_pairs.csv) · [相对 R99 区间](results/reference_bootstrap.csv) · [设备配对 AUROC](results/auroc_paired.csv) · [逐台排除](results/jackknife.csv) · [分数组合限制](results/dominance.csv) · [注册和提名分解](results/nomination_transition.csv) · [提名新旧](results/nominee_age.csv) · [相对同轮对照的 AUROC](results/auroc_ablation.csv) · [误收率 0 至 10% 的积分](results/low_far.csv) · [提名变更与同名重开](results/nominee_switch.csv) · [投影与真名贡献](results/library_fit.csv) · [R88 原生距离](results/neighbor_reference.csv)

|已注册|已知接收|正确接收|未知拒识|开集 H|AUROC|正确损失|R67 H|
|---:|---:|---:|---:|---:|---:|---:|---:|
|6|86.46%|80.90%|51.32%|62.80%|82.67%|6.25 pp|59.16%|
|11|72.35%|61.17%|59.42%|60.28%|75.00%|11.36 pp|54.97%|
|16|69.14%|56.77%|68.85%|62.23%|75.89%|14.45 pp|57.74%|
|26|66.35%|50.40%|74.38%|60.08%|76.55%|14.18 pp|58.33%|

### 各方法的 AUROC

|拒识方法|6 台|11 台|16 台|26 台|
|---|---:|---:|---:|---:|
|quartet|86.79%|78.78%|78.02%|70.05%|
|peak_event|86.79%|79.51%|79.18%|73.49%|
|weighted|84.84%|77.82%|77.54%|71.95%|
|pa_event|83.81%|71.99%|74.95%|76.70%|
|exact_offset|83.87%|72.62%|74.75%|77.31%|
|linear_link|82.17%|74.89%|75.82%|76.59%|
|nearest_fit|82.45%|74.96%|75.76%|76.71%|
|library_fit（主版）|82.67%|75.00%|75.89%|76.55%|

已知和未知分别按设备等权，同分计半。主表统计所有已知，提名正确时的条件 AUROC 另见[条件排序](results/triage.csv)。


末轮比 R67 多接对 19 条，同时多拒掉 52 条正确提名。拦下 69 条已知错认，新增 2 条已知错认。纠回 59 条未知误收，新增 13 条未知误收。三批先拒后接对比例为 24.58%、27.08%、19.79%。末轮近邻拒识 74.31%，最弱未知设备 11-20 拒对 8/48。03/15 与 03/23 的 H 为 62.47% 与 57.67%，低仰角城市为 48.59%。当前为 WiSig RX1-20 单接收机、单种子、固定顺序 5-shot 开发记录。P0 未过，其他接收机、支持预算与独立复验仍待开展。

### 凸包降低距离，也让未知更容易被解释

|26 台分组|样本数|最近中心单项 AUROC|整库单项 AUROC|整库相似度均值|等效中心数|
|---|---:|---:|---:|---:|---:|
|R88 正确提名|806|70.47%|67.70%|0.5707|4.58|
|R88 错误提名|442|40.15%|48.68%|0.5319|6.95|
|全部已知|1248|59.73%|60.96%|0.5569|5.42|
|全程未知|480|—|—|0.5365|5.98|

单项 AUROC 以同轮未知为比较组，未知自身不另列。等效中心数为 1/Σαᵢ² 的分组均值。错误提名中，真实设备平均权重为 0.0601，实际被提名设备为 0.1173，仅 28/442 条把最高权重分给真名。对错误提名的拟合增量为 0.1982，未知为 0.1910。增量在错误提名对未知上的 AUROC 为 56.95%，在正确提名上仅 35.21%。整库投影的一部分收益可能来源于多台设备共有的变化。

6、11、16、26 台时，该分量单独处理错误提名的 AUROC 从最近中心的 56.88%、43.10%、39.72%、40.15% 变为 69.69%、52.38%、45.92%、48.68%。6 台和 26 台差距较大。当前不同阶段的已知与未知组成也在变化，需结合固定组解读。

### 数值检查与工作点

使用原 R88 发布的几何模型和登记状态，逐一比较同一接收机的登记 ID、设备名和原生距离，四前缀共 5445 个包与中心的组合。距离最大绝对误差小于 1.34×10⁻⁷，支持的最近中心均一致。查询投影的目标函数误差上界最大约 8.33×10⁻¹⁶，已接近双精度舍入尺度。原六路响应与 R99 控制分数匹配。数值误差不足以解释跨日拒识的差距。

完整系统主版与最近中心相比，四阶段 AUROC 差为 +0.222、+0.032、+0.129、−0.158 个百分点，设备配对区间均含零，末轮为 [−0.513, +0.142]。末轮相对 R99 的 AUROC 差 −0.032 个百分点，区间 [−0.432, +0.301]。主版比 R99 找回 5 条正确提名、额外丢掉 3 条，新增已知误认 3 条，纠正 2 条未知并新增 4 条未知误收。H 差 −0.021 个百分点，区间 [−0.594, +0.428]。整体正确和错误提名的条件 AUROC 分别约为 83.74% 和 63.44%。

将误收数限定在 48 条的事后排序诊断中，主版可接对 443 至 446 条，最近中心 445 至 451 条，R99 为 445 至 456 条。0 至 10% FAR 的平均正确接收分别为 28.07%、28.23%、28.11%。未调整实际门限。

### 更新与待解决问题

同一批永久未知误收数为 188、150、129、123，三次净增均低于 2 个百分点。最后一步未改变提名的未知有 11 条重开、16 条关闭，改提新名时有 2 条重开、3 条关闭。末轮近邻拒识为 74.31%，仍低于 P1 的 85%。末批对全程未知的 AUROC 从登记前 55.41% 到更新库保留旧提名的 62.39%，提名也更新后为 70.46%。297 条正确提名中有 95 条先拒后接对，94 条此前已经放行，108 条仍被拒。下一步检验打散身份归属后是否仍有类似的整库解释力。

### 复现

VERIFIED。独立入口 `experiments.osr.named_library.Membership`，候选验证主列 library_fit。原 verify_one 仍独立预判，verify_claim 按指定注册名选择。已核对四阶段 R67 判定位、无提名原版、候选表和绑定列。状态 6314464、11572456、16831648、27345740 字节。末轮支持提取 0.941 秒，拟合 8.966 秒。合成单包中位 439.12 ms、P95 462.21 ms。GPU 峰值预留 1618 MiB。末轮 1728 条决策耗时 7.321 秒，两路特征从同份 practical 观测重新提取，决策耗时只计生成完整验证表，不含前端及后续按名取列。合成单包计时已包含按名取列，不含 R88 计算。

独立评分后从发布目录用同一 Python 和配置路径经标准输入执行 `tools/osr_fixed_panel.py`、`tools/osr_registered_risks.py`、`tools/osr_equal_error_budget.py`、`tools/osr_named_diagnostic.py`、`tools/osr_claimed_pairs.py`、`tools/osr_omit_unknown.py`（载入 `tools/osr_equal_error_budget.py` 的 crossing）、`tools/osr_r88_dominance.py`（载入 `tools/osr_dominance.py` 函数）、`tools/osr_auc_pairs.py`（配置后追加 `76 89 91 99`）、`tools/osr_nomination_transition.py`（配置后追加 `89 90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111`）、`tools/osr_nominee_age.py`、`tools/osr_low_far.py`、`tools/osr_nominee_switch.py`、`tools/osr_library_fit.py`、`tools/osr_neighbor_reference.py`。同轮消融的 AUROC 在 `osr_auc_pairs.py` 原命令后追加 `--control-arm nearest_fit`。相对 R99 的区间在重采样命令末尾追加 linear_link。成对重采样 20000 次用 `tools/osr_growth_bootstrap.py <结果目录> library_fit`，种子 20261227。核对 288 项单轮选择和 17028 项跨轮选择。

## 事前登记

本轮回到全 practical，固定用户指定的 R88 主方法。已查 SCALR r94 预算矩阵、REC 第 46 轮与 OSR r110，本轮沿用原版 `7b9fa1594d96b9d6394f2f081669e4c3a7d52959`，复用 [R88 联测](../20261227-phase2-osr-clean-r88-wisig-s2026092701-r01/report.md)中 practical 侧四个阶段的冻结身份提名。S0Q0 不经 DURA。OSR 仍独立处理同一份观测的接收和 DURA 特征，单独出分，冻结全名评分表后按设备名和不透明 ID 关联。只对 R88 真实支持的路径计分。

### 已登记但提名错误时，整库是否仍能解释单包

[R110](../20261226-phase2-osr-continual-wisig-s2026092701-r110/report.md) 中，未恢复路径的七路特征和子带近邻在错误提名组对未知的单项 AUROC 只有 34.64%。本轮将新增证据改为与提名无关的登记库匹配，原 R88 保持冻结。区别于 R72 的频谱均值子空间与 R106 的单设备五包凸组合，当前拟合对象为所有设备中心，并在收缩的特征空间上追加 R88 的标签坐标。投影问题参考 [Wolfe 的多面体最近点](https://research.ibm.com/publications/finding-the-nearest-point-in-a-polytope) 和 [Wang、Carreira-Perpiñán 的单纯形投影](https://arxiv.org/abs/1309.1541)。

沿用 R110 的七路未恢复 PAMF 分量和每个支持折独立估计的对齐权重，得到支持核 G。当前有 n 台，每台 k 条，Y 为设备指示矩阵，M=Y/k，E=I−YMᵀ。令 λ=tr(EGE)/(nk−n)，A=E(EGE+λI)⁻¹E，W=I−AG。白化核 K 是 GW 的对称化，标签映射 T=√2(K+0.1I)⁻¹Y。该定义对应 SCALR R88 的原生特征距离 `spaces[2]`，保留归一化之前的绝对量。对单条查询到登记库的核向量 u，附加坐标 z=uWT，设备标签中心 L=MᵀKT。查询模平方为 d=1−uAuᵀ+‖z‖²，查询对中心的内积向量 p=uWM+zLᵀ，中心 Gram 矩阵 C=MᵀKM+LLᵀ。

第 6 列 R99 linear_link。第 7 列 nearest_fit 在单个中心上取最小距离平方 D₁=minᵢ(d−2pᵢ+Cᵢᵢ)。第 8 列 library_fit 取 D₂=min(d−2pα+αᵀCα)，其中 α 非负且和为一。从最近中心出发，以 HCH 最大特征值的倒数为半目标函数的步长，H=I−11ᵀ/n，做 96 次逐样本投影梯度更新。令 g=Cα−pᵀ，输出上界 2(αᵀg−minᵢgᵢ) 检查优化误差。权重只描述本包相对当前注册库的投影，不写回下一条查询或注册状态，预测侧不汇总查询。独立评分保留冻结证据用于分析。

两版分别在同一 R99 十二维中只加一个 1/(1+D)，所有候选共享此标量。保持五个位置折和整台隐藏，每折重新估计全部权重、白化、标签映射和中心。仍由 PAMF 代理提名构造 OAS 线性判别，固定 b+对数比/2。对新增的整库证据，检验能否在不损伤正确提名的情况下改善错认组排序，同时核对两组距离是否同样改善未知拟合。

### 判据与对照

原 R88 注册值仅在评分后核对。逐阶段及六场景报告 C、A、R、损失、H、AUROC、正确与错误提名分组、0 至 10% 误收区间平均正确接收。配对重采样 20000 次，对照 R99 及最近中心。检查固定未知的变化与新增接对，报告数值误差、成本和未完成项。四阶段及六主要场景均在同一工作点 C、R ≥90% 且正确损失 ≤2 个百分点方可扩展矩阵。禁止查询拟合、调阈、重选或覆盖既有提名。

### 运行约定

仅在已曝光 WiSig RX1-20，沿用 r02 的 p2_min_v1、VALIDATED_ONCE 及原四个 split，K=5，03/08 依次注册 6、11、16、26 台，03/15 和 03/23 共 1728 条查询，全部一条记录一份 practical。PAMF 三视图种子 2026092701、DURA R69、C8 与 r47 的 4448 字节参数表冻结，历史源端选择及物理角色沿用核准的同一 F0。无新增地面原始 IQ、逐条源特征或源拟合。对同一份 practical 注册观测重新提取原始与 DURA 特征。查询从原冻结 practical 接收 IQ 重新提取双路特征，同一份查询特征按注册前缀逐条验证，无跨查询归一化或自适应。无跨查询统计，四阶段全名表冻结后关联 R88 提名，独立评分进程核对绑定后才使用真值。

OSR 为唯一执行方。提交 `2617f09d130a3489b78e80357546bb32674c1ee7`，N607 CVS-RFFI Python 3.10.19、NumPy 2.2.5，前端 FP32 TF32off，估计 FP64。CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase2-osr-continual-wisig-s2026092701-r111-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261226-phase2-osr-continual-wisig-s2026092701-r111`。N607 GPU 0、1 优先，0–7 共享预约，4096 MiB 加 3072 MiB 余量，保护在跑任务。9 项针对性测试与本候选的独立 P0/P1 检查通过。真实权重无查询检查在预测进程首步。角色、版本、目录冲突、非有限结果或系统错误时停止本行。预期四份状态和预测、288 行分组指标、逐设备明细及配对改判。

```sh
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:code /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.osr.launch configs/osr_named_library.json
```

## 发布和执行

VERIFIED。发布包 729318 字节，两端 SHA256 一致，f57cc54e943472d056d275d59fe7f9d3363ce7b882272c26150e62114e145288。远端目录和编译已核实。

VERIFIED。控制器 3144638，子进程 3144649，GPU 0 启动空闲 10031 MiB，预留 4096 MiB。实际命令和工作目录一致，日志从 282 增至 724 字节，真实权重无查询检查通过。
