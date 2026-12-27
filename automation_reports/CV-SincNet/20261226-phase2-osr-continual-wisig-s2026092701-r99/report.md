# 六路证据限幅、反双曲正弦与线性比较 · R88 联测

- run_id：`20261226-phase2-osr-continual-wisig-s2026092701-r99`
- group_id：`phase2-osr-continual-wisig`；类别：`cvs`；阶段：`Phase2-OSR-development`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（已核对独立评分、逐条改判和成本）

## 联测结论

**R99 线性版解除幅度上限后，末轮 AUROC 为 76.59%，H 为 60.11%。** 在此前确定无法纠正的 31 条末轮未知误收中，实际纠回 0 条。分数允许大幅改变，而新证据仍不足以推翻这些强匹配。

[跨轮对照](../../../docs/OSR_R88_DEVELOPMENT.html) · [本轮交互](compare.html) · [各场景](results/metrics.csv) · [设备](results/devices.csv) · [改判](results/pairs.csv) · [按设备重采样](results/paired_bootstrap.csv) · [固定组](results/fixed_panel.csv) · [注册风险](results/roles.csv) · [相同误收数](results/matched_counts.csv) · [开闭](results/openings.csv) · [新增提名](results/claims.csv) · [条件排序](results/triage.csv) · [成本](results/status.json) · [候选改判](results/named.csv) · [同名比较](results/claimed_pairs.csv) · [相对 R96 区间](results/reference_bootstrap.csv) · [设备配对 AUROC](results/auroc_paired.csv) · [逐台排除](results/jackknife.csv) · [分数组合限制](results/dominance.csv) · [注册和提名分解](results/nomination_transition.csv) · [提名新旧](results/nominee_age.csv) · [限幅区间内外](results/offset_effect.csv)

|已注册|已知接收|正确接收|未知拒识|开集 H|AUROC|正确损失|R67 H|
|---:|---:|---:|---:|---:|---:|---:|---:|
|6|85.07%|79.86%|52.78%|63.55%|82.17%|7.29 pp|59.16%|
|11|71.78%|60.98%|61.83%|61.41%|74.89%|11.55 pp|54.97%|
|16|68.10%|56.38%|69.58%|62.29%|75.82%|14.84 pp|57.74%|
|26|65.95%|50.24%|74.79%|60.11%|76.59%|14.34 pp|58.33%|

### 各方法的 AUROC

|拒识方法|6 台|11 台|16 台|26 台|
|---|---:|---:|---:|---:|
|quartet|86.79%|78.78%|78.02%|70.05%|
|peak_event|86.79%|79.51%|79.18%|73.49%|
|weighted|84.84%|77.82%|77.54%|71.95%|
|pa_event|83.81%|71.99%|74.95%|76.70%|
|exact_offset|83.87%|72.62%|74.75%|77.31%|
|joint_pair|82.35%|74.90%|76.08%|76.83%|
|soft_link|82.26%|74.90%|75.95%|76.71%|
|linear_link（主版）|82.17%|74.89%|75.82%|76.59%|

已知和未知分别按设备等权，同分计半。主表统计所有已知，提名正确时的条件 AUROC 另见[条件排序](results/triage.csv)。


末轮比 R67 多接对 20 条，同时多拒掉 55 条正确提名。拦下 71 条已知错认，新增 1 条已知错认。纠回 57 条未知误收，新增 9 条未知误收。三批先拒后接对比例为 24.17%、28.75%、20.21%。末轮近邻拒识 74.31%，最弱未知设备 11-20 拒对 10/48。03/15 与 03/23 的 H 为 62.10% 与 58.09%，低仰角城市为 48.50%。当前为 WiSig RX1-20 单接收机、单种子、固定顺序 5-shot 开发记录。P0 未过，其他接收机、支持预算与独立复验仍待开展。

### 逐条复核解除限幅的收益

|阶段|原本必误收|线性版从中纠回|原本必拒的正确提名|线性版从中恢复|线性修正量绝对值超过 1|相对 R96 净少误收|相对 R96 净多接对|
|---|---:|---:|---:|---:|---:|---:|---:|
|6|398|0|2|0|98|12|−1|
|11|248|0|14|0|100|7|−3|
|16|128|1|14|0|246|14|−1|
|26|31|0|15|0|145|4|−2|

以 R67 基础分数 b≥1 的未知记录、b<−1 的正确提名分别定义两组，使用原冻结零阈值。四轮是同一批查询，分组会变。asinh 对两组均没有纠正。线性版在 16 台时纠回 1 条原必误收，其他净收益均来自原限幅区间允许改判的样本。末轮大幅调整的 145 条里仍包含大量和基础分数同向或不足以翻转的情况。

### 工作点与完整排序

|26 台方法|AUROC|已知接收|正确接收|未知拒识|开集 H|误收 48 条时可接对|
|---|---:|---:|---:|---:|---:|---:|
|R96 tanh|76.83%|66.83%|50.40%|73.96%|59.95%|460|
|asinh|76.71%|66.35%|50.40%|74.58%|60.15%|453 至 458|
|线性|76.59%|65.95%|50.24%|74.79%|60.11%|445 至 456|

主版相对 R96，末轮 03/15 少接对 1 条并少误收 1 条，03/23 少接对 1 条并少误收 3 条。已有组接对 437 条，末批 190 条，联合成功 97/480。全程未知误收为 178、142、126、121 条。末轮新增 12 条、纠回 17 条，81 条全程放行。与 R96 配对重采样，末轮 AUROC 差为 −0.245 个百分点，95% 区间 [−0.513, +0.002]，H 差为 +0.16 个百分点，区间 [−0.19, +0.65]。单看冻结点 H 会漏掉严控误收时的正确数下降。

当 R88 提出已有组姓名时，正确提名与同组全程未知间的条件 AUROC 从 86.21% 变为 86.06%。当提名为本批设备时，从 76.30% 升至 77.67%。在后一组上，单看修正增量的排序达 84.22%。需要直接检查仅用六路验证证据时两组的排序及接收情况，分辨基础分数的帮助与干扰。

### 复现

VERIFIED。独立入口 `experiments.osr.named_link.Membership`，候选验证主列 linear_link。原 verify_one 仍独立预判，verify_claim 按指定注册名选择。已核对四阶段 R67 判定位、无提名原版、候选表和绑定列。状态 6198440、11359672、16522104、26843436 字节。末轮支持提取 1.121 秒，拟合 6.659 秒。合成单包中位 458.75 ms、P95 485.59 ms。GPU 峰值预留 1302 MiB。末轮 1728 条决策耗时 0.095 秒，复用判定前的盲响应，决策耗时只计生成完整验证表，不含前端及后续按名取列。合成单包计时已包含按名取列，不含 R88 计算。

独立评分后从发布目录用同一 Python 和配置路径经标准输入执行 `tools/osr_fixed_panel.py`、`tools/osr_registered_risks.py`、`tools/osr_equal_error_budget.py`、`tools/osr_named_diagnostic.py`、`tools/osr_claimed_pairs.py`、`tools/osr_omit_unknown.py`（载入 `tools/osr_equal_error_budget.py` 的 crossing）、`tools/osr_r88_dominance.py`（载入 `tools/osr_dominance.py` 函数）、`tools/osr_auc_pairs.py`（配置后追加 `76 89 91 96`）、`tools/osr_nomination_transition.py`（配置后追加 `89 90 91 92 93 94 95 96 97 98 99`）、`tools/osr_nominee_age.py`、`tools/osr_bounded_offset.py`。相对 R96 的区间在重采样命令末尾追加 joint_pair。成对重采样 20000 次用 `tools/osr_growth_bootstrap.py <结果目录> linear_link`，种子 20261227。核对 288 项单轮选择和 12276 项跨轮选择。

## 事前登记

本轮回到全 practical，固定用户指定的 R88 主方法。已查 SCALR r94 预算矩阵、REC 第 46 轮与 OSR r98，本轮沿用原版 `7b9fa1594d96b9d6394f2f081669e4c3a7d52959`，复用 [R88 联测](../20261227-phase2-osr-clean-r88-wisig-s2026092701-r01/report.md)中 practical 侧四个阶段的冻结身份提名。S0Q0 不经 DURA。OSR 仍独立处理同一份观测的接收和 DURA 特征，单独出分，冻结全名评分表后按设备名和不透明 ID 关联。只对 R88 真实支持的路径计分。

### 对同一六路证据解除硬性幅值上限

[R98 评分侧上界](../20261226-phase2-osr-continual-wisig-s2026092701-r98/results/offset_bound.csv) 表明，仅靠 R67 裕量加绝对值不超过 1 的修正，28 个 P0 分组中有 17 个即使允许任意阈值也无法达标。优先检验实际分数在这个区间外是否还有有效证据。[R90](../20261226-phase2-osr-continual-wisig-s2026092701-r90/report.md) 比较过单候选双核的线性修正。这里固定 [R96](../20261226-phase2-osr-continual-wisig-s2026092701-r96/report.md) 的六路竞争与联合判别，再加中间形式以区分完全放开和保留压缩。参考 [BOSARIS 的验证分数校准研究](https://arxiv.org/abs/1304.2865)，将固定工作点与全排序分开评价。

令 b 为 R67 的 exact_offset，l 是 R96 用注册支持五折和整台留出得到的 12 维线性判别对数比，d=l/2。第 5 列 b，第 6 列 b+tanh(d)，第 7 列 b+asinh(d)，第 8 列主版 b+d。三种增量在零点取值和一阶导数一致。asinh(d)=log(d+√(1+d²)) 随幅度近似对数增长，保留符号和无界性。三列使用相同的已有 R96 公式、支持、协方差收缩、R88 提名及零门限。各前缀独立估计，不继承 R98 的频率修正。

### 判据与消融

全阶段报告 AUROC、正确接收、未知拒识和正确损失。核对原本必误收的未知中实际纠回数、原本必拒的正确提名实际恢复数，以及放开幅度后额外破坏的正确判定。定量区分数学容许纠错与实际纠错，比较末批注册联合成功、等误收预算和逐设备改判。P0 仍须四阶段总体与六个场景同一冻结点 C、R ≥90% 且正确损失 ≤2 个百分点。未通过不扩矩阵。不得从查询拟合增量、选列或定阈值。

### 运行约定

仅在已曝光 WiSig RX1-20，沿用 r02 的 p2_min_v1、VALIDATED_ONCE 及原四个 split，K=5，03/08 依次注册 6、11、16、26 台，03/15 和 03/23 共 1728 条查询，全部一条记录一份 practical。PAMF 三视图种子 2026092701、DURA R69、C8 与 r47 的 4448 字节参数表冻结，历史源端选择及物理角色沿用核准的同一 F0。无新增地面原始 IQ、逐条源特征或源拟合。对同一份 practical 注册观测重新提取原始与 DURA 特征。单条查询重放 r87 同前缀的四组未合并证据、通道相似度与六路逐台偏相关，核对 ID、注册顺序与特征版本，未读取判定、预测分数或逐条真值。无跨查询统计，四阶段全名表冻结后关联 R88 提名，独立评分进程核对绑定后才使用真值。

OSR 为唯一执行方。提交 `b3cd5fadd94930a749b8534fe602746e0a0d6c61`，N607 CVS-RFFI Python 3.10.19、NumPy 2.2.5，前端 FP32 TF32off，估计 FP64。CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase2-osr-continual-wisig-s2026092701-r99-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261226-phase2-osr-continual-wisig-s2026092701-r99`。N607 GPU 0、1 优先，0–7 共享预约，4096 MiB 加 3072 MiB 余量，保护在跑任务。7 项针对性测试与本候选的独立 P0/P1 检查通过。真实权重无查询检查在预测进程首步。角色、版本、目录冲突、非有限结果或系统错误时停止本行。预期四份状态和预测、288 行分组指标、逐设备明细及配对改判。

```sh
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:code /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.osr.launch configs/osr_named_link.json
```

## 发布和执行

VERIFIED。发布包 718143 字节，两端 SHA256 一致，c94671bb2ea2efd5c101f0a2fa5bc45c80b753ae3812301b8051191cab98dbf2。远端目录和编译已核实。

VERIFIED。控制器 3038741，子进程 3038752，GPU 0 启动空闲 10027 MiB，预留 4096 MiB。实际命令和工作目录一致，日志从 280 增至 738 字节，真实权重无查询检查通过。
