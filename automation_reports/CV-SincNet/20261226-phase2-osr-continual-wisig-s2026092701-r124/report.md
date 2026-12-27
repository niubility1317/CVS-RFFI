# 地面 PAMF 浅层指纹训练与独立动态拒识 · R88 联测

- run_id：`20261226-phase2-osr-continual-wisig-s2026092701-r124`
- group_id：`phase2-osr-continual-wisig`；类别：`cvs`；阶段：`Phase1-PAMF+Phase2-OSR-development`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（已核对独立评分、逐条改判和成本）

## 联测结论

首轮实际训练地面 PAMF 底层指纹分支，原默认头与 R88 预测路径保持。代理未知排序提升没有迁移到新设备开集。主版末轮少接对 2 条，多误收 15 条，保留原基准。

[跨轮对照](../../../docs/OSR_R88_DEVELOPMENT.html) · [本轮交互](compare.html) · [各场景](results/metrics.csv) · [设备](results/devices.csv) · [改判](results/pairs.csv) · [按设备重采样](results/paired_bootstrap.csv) · [固定组](results/fixed_panel.csv) · [注册风险](results/roles.csv) · [相同误收数](results/matched_counts.csv) · [开闭](results/openings.csv) · [新增提名](results/claims.csv) · [条件排序](results/triage.csv) · [成本](results/status.json) · [候选改判](results/named.csv) · [同名比较](results/claimed_pairs.csv) · [相对 R99 区间](results/reference_bootstrap.csv) · [设备配对 AUROC](results/auroc_paired.csv) · [逐台排除](results/jackknife.csv) · [分数组合限制](results/dominance.csv) · [注册和提名分解](results/nomination_transition.csv) · [提名新旧](results/nominee_age.csv) · [相对同轮对照的 AUROC](results/auroc_ablation.csv) · [误收率 0 至 10% 的积分](results/low_far.csv) · [提名变更与同名重开](results/nominee_switch.csv) · [八种判定的共同错误](results/common_errors.csv) · [单项证据 AUROC](results/physical.csv) · [更换身份提名的上界](results/name_bounds.csv) · [全名拒绝的证据拆分](results/common_offset.csv) · [地面训练及代理诊断](results/source.json) · [各表示的新旧类检索](results/feature_roles.csv) · [登记内有效维度](results/support_geometry.csv) · [二十列共同错误](results/residual_twenty.csv)

|已注册|已知接收|正确接收|未知拒识|开集 H|AUROC|正确损失|R67 H|
|---:|---:|---:|---:|---:|---:|---:|---:|
|6|84.03%|79.17%|53.40%|63.78%|80.04%|7.99 pp|59.16%|
|11|72.73%|62.31%|60.25%|61.26%|74.71%|10.23 pp|54.97%|
|16|67.58%|55.73%|69.58%|61.89%|76.11%|15.49 pp|57.74%|
|26|66.51%|50.08%|71.67%|58.96%|75.72%|14.50 pp|58.33%|

### 各方法的 AUROC

|拒识方法|6 台|11 台|16 台|26 台|
|---|---:|---:|---:|---:|
|quartet|86.79%|78.78%|78.02%|70.05%|
|peak_event|86.79%|79.51%|79.18%|73.49%|
|weighted|84.84%|77.82%|77.54%|71.95%|
|pa_event|83.81%|71.99%|74.95%|76.70%|
|exact_offset|83.87%|72.62%|74.75%|77.31%|
|linear_link|82.17%|74.89%|75.82%|76.59%|
|pamf_metric|79.95%|74.99%|76.04%|75.93%|
|pamf_open（主版）|80.04%|74.71%|76.11%|75.72%|

已知和未知分别按设备等权，同分计半。主表统计所有已知，提名正确时的条件 AUROC 另见[条件排序](results/triage.csv)。


末轮比 R67 多接对 22 条，同时多拒掉 59 条正确提名。拦下 61 条已知错认，新增 0 条已知错认。纠回 47 条未知误收，新增 14 条未知误收。三批先拒后接对比例为 26.67%、28.75%、20.83%。末轮近邻拒识 72.92%，最弱未知设备 11-20 拒对 8/48。03/15 与 03/23 的 H 为 61.07% 与 56.81%，低仰角城市为 48.10%。当前为 WiSig RX1-20 单接收机、单种子、固定顺序 5-shot 开发记录。P0 未过，其他接收机、支持预算与独立复验仍待开展。

### 地面特征与数据隔离

两进程起始的度量损失均为 1.759020，排序项均为 1.486703。各训练 840 步后独立导出，未保存优化器、样本级信息、源特征、统计库或额外分类头。每版有 8 个 FP32 张量、15408 个参数，净载荷 61632 字节，NPZ 文件 63736 字节。两个文件本机均通过仅参数加载。V 只在导出后做临时检索诊断，未参与模型、阈值或归一化选择。训练汇总的 target_reads、query_reads、unlabeled_reads、validation_updates、base_updates 和 default_head_updates 均为 0。原始 PAMF 继承的是已核实的 F0 半监督配方，新分支训练不读取 U_s。

|地面分支|含源验证耗时|峰值显存预留|clean 原型识别|clean 代理 AUROC|practical 原型识别|practical 代理 AUROC|
|---|---:|---:|---:|---:|---:|---:|
|仅度量|42.91 s|1112 MiB|91.78%|95.93%|67.33%|81.40%|
|度量与排序|46.18 s|1112 MiB|92.89%|97.77%|70.44%|84.54%|

两版在相同 900 条 V 的两种视图上对原识别器有无只读钩子的默认头输出逐值比较，最大差均为 0。表中为新增分支在每种视图的 450 个探针上的检索结果，不是默认头成绩。原模型及闭集推理代码不变，七视图沿用原冻结模型的已完成正式记录，未将其冒充额外指纹层的成绩。星上进程 3277397 在两版 GROUND_COMPLETE 后独立启动，GPU 0 当时余量 17490 MiB，命令、目录、真实权重前向及日志增长均核实。四阶段原 R88 提名沿用同一文件，B 分别为 87.15%、72.54%、71.22%、64.58%。

### 为何源代理收益不足

下表在末轮完整注册状态分别考察表示对新设备的区分能力。有效维度用中心化 Gram 矩阵 G 的 tr(G)²/tr(G²)，是特征能量分布指标。留包仅比较 20 台新增的 100 条合法支持，每次所有设备移除同一位置。跨日用全 26 台库，在 960 条新增设备查询上按各路偏相关独立取最高姓名，和完整 R88 分开报告。

|表示|新增设备有效维度|类内／类间平均平方距离|新增设备留包近邻|跨日新增设备定位|R88 指定名对未知 AUROC|
|---|---:|---:|---:|---:|---:|
|原 PAMF 核|38.01|0.723|72.00%|54.37%|58.83%|
|仅度量|5.65|0.485|47.00%|34.69%|51.84%|
|度量与排序|5.46|0.530|46.00%|31.35%|53.51%|

主版对原始六类的跨日定位为 45.14%，最后一批仅 22.71%。输入宽度和核形式不同，有效维度低是现象，尚未通过单变量对照证明它是迁移不足的原因。下一步检验保留低层变化与抵抗信道扰动能否同时改善。

### 真实工作点和风险

主版末轮与 R99 配对，挽回 13 条正确提名、失去 15 条，已知错认拦回 6 条、新增 15 条。未知误收拦回 2 条、新增 17 条。未知拒识差 −3.125 个百分点，按设备重采样的 95% 区间 [−5.208，−1.458]。AUROC 相对 R99 为 −0.862 个百分点，区间 [−2.293，+0.185]。相对仅度量为 −0.206 个百分点，区间 [−1.008，+0.478]。两日 AUROC 为 79.36% 和 72.05%，低仰角城市为 68.75%。提名正确与提名错误的条件 AUROC 分别为 83.27%、61.96%。

二十列共同误拒 121 条中救回 2 条，原 560 条共同正确提名损失 2 条。92 条共同误收和其中 56 条持续误收均未拦回，295 条共同拒对的未知又误收 4 条。固定未知误收数为 174、152、128、136，末次上升 1.67 个百分点。同名重开 13 条、关闭 7 条，改成本批姓名后重开 4 条、关闭 2 条。近邻未知拒识 72.92%，误收至本批 2.78%。末批 297 条正确提名中，100 条先拒再接对、86 条此前已放行、111 条被拒。当前 625 条正确接收与 136 条未知误收，距目标还差 157 条、88 条。

### 复现

VERIFIED。独立入口 `experiments.osr.named_ground.Membership`，候选验证主列 pamf_open。原 verify_one 仍独立预判，verify_claim 按指定注册名选择。已核对四阶段 R67 判定位、无提名原版、候选表和绑定列。状态 6237716、11431720、16626924、27013028 字节。末轮支持提取 0.884 秒，拟合 8.505 秒。合成单包中位 298.72 ms、P95 307.73 ms。GPU 峰值预留 1618 MiB。末轮 1728 条决策耗时 7.958 秒，两路特征从同份 practical 观测重新提取，决策耗时只计生成完整验证表，不含前端及后续按名取列。合成单包计时已包含按名取列，不含 R88 计算。

独立评分后从发布目录用同一 Python 和配置路径经标准输入执行 `tools/osr_fixed_panel.py`、`tools/osr_registered_risks.py`、`tools/osr_equal_error_budget.py`、`tools/osr_ground_identity.py`、`tools/osr_twenty_errors.py`、`tools/osr_name_bounds.py`、`tools/osr_common_offset.py`、`tools/osr_residual_errors.py`、`tools/osr_physical_field.py`、`tools/osr_named_diagnostic.py`、`tools/osr_claimed_pairs.py`、`tools/osr_omit_unknown.py`（载入 `tools/osr_equal_error_budget.py` 的 crossing）、`tools/osr_r88_dominance.py`（载入 `tools/osr_dominance.py` 函数）、`tools/osr_auc_pairs.py`（配置后追加 `76 89 91 99`）、`tools/osr_nomination_transition.py`（配置后追加 `89 90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 121 122 123 124`）、`tools/osr_nominee_age.py`、`tools/osr_low_far.py`、`tools/osr_nominee_switch.py`。同轮消融的 AUROC 在 `osr_auc_pairs.py` 原命令后追加 `--control-arm pamf_metric`。相对 R99 的区间在重采样命令末尾追加 linear_link。登记内几何用 `tools/osr_ground_geometry.py named_ground <本轮 osr 状态目录>`，计算有效维度和留包定位率。成对重采样 20000 次用 `tools/osr_growth_bootstrap.py <结果目录> pamf_open`，种子 20261227。核对 288 项单轮选择和 22176 项跨轮选择。

## 事前登记

本轮回到全 practical，固定用户指定的 R88 主方法。已查 SCALR r94 预算矩阵、REC 第 46 轮与 OSR r123，本轮沿用原版 `7b9fa1594d96b9d6394f2f081669e4c3a7d52959`，复用 [R88 联测](../20261227-phase2-osr-clean-r88-wisig-s2026092701-r01/report.md)中 practical 侧四个阶段的冻结身份提名。S0Q0 不经 DURA。OSR 仍独立处理同一份观测的接收和 DURA 特征，单独出分，冻结全名评分表后按设备名和不透明 ID 关联。只对 R88 真实支持的路径计分。

### 地面扩展 PAMF，不改原识别路径

用户扩大研发范围至地面 PAMF 底层特征与动态拒识。已有另一条冻结权重投影对照 `20261227-phase2-pamf-osr-wisig-s2026092701-r01`，本轮独立增加可训练的特征提取层。参考[原型网络](https://arxiv.org/abs/1703.05175)及[小样本开集的任务式学习](https://openaccess.thecvf.com/content_CVPR_2020/html/Liu_Few-Shot_Open-Set_Recognition_Using_Meta-Learning_CVPR_2020_paper.html)，检验跨域同机匹配之外的留设备排序能否改善未注册设备的分离。

地面只使用 Main split F0。父 PAMF 来自 `20261027-phase1-pamf-repl-shuffled-views-m16-r02`，代码 `3ff8f4b7e85b5608f5b45350aa18081499a7ef1d`，seed 2026092701，固定三视图、50 轮 11100 步、默认头，原 L_s 与隐藏 TX 的 U_s 半监督，目标与 U 真值访问均为零。以原训练完成记录、实际标签映射及全部物理角色核对继承。原识别器和归一化保持 eval，底层时域 t1 的 72 通道和 PA 的 pa_b2 的 64 通道只读。取八相位激活均值，clean 和恢复波形使用 [10,55)，延迟后的接收信号使用 [16,61)。新增 136→48 点卷积、5 点逐通道卷积、48→48 点卷积、组归一化，按位置求均值和标准差后映射为 64 维单位向量。无额外分类头。原始识别路径未改变，原七视图跨接收机及跨接收机与日期闭集记录复用，新增验证中实测保留原 logit。

### 输入权限与训练

独立地面进程 `experiments.pamf_ground.train` 只接收分支名。直接从原 Phase1 发布、F0 合同加载，不接收 Phase2 配置或查询路径。L_s 为 5 RX × 3 天 × 6 台 × 70 条，索引与元数据均匹配合同后按原序使用。各条一份 clean 和一份由本条生成的六景混合 practical，使用地面独立种子。U_s 不读取样本和真值。单一 V 在参数导出后按每个 RX、日期和设备取前 10 条，共 900 条。V 的邻接 RX、异日 5 对 5 比较只报告原始与模拟的识别及 6 轮留设备代理 AUROC，不更新任何状态或选权。父 PAMF 见过原六类，代理任务用于验证抽取层，不宣称为真正未见发射机。无 OE 或其他设备输入。

两版同初始化，模型 seed 2026092701、配对 seed 2026092702、地面接收机、场景、信道种子 2026122741 至 2026122743。每步跨 RX 且跨日，六类各 5 个支持、5 个探针。每条 L_s 在支持位置使用 4 次。对 clean、practical 两项等权。支路共同使用归一化中心余弦乘 12 的交叉熵。主版再加 0.5 倍排序损失。逐一隐藏 u 的中心，取其探针对其他 5 台的最大相似度 b；其他 5 台的探针对本机中心的相似度为 a。取所有合法配对 softplus(12(b−a+0.10)) 均值。AdamW 起始 0.002、权重衰减 0.001、余弦下降，固定 840 步，不按验证或目标指标重排。两个独立目录均完成后才接入星上，只导出命名参数 FP32 数组，逐条特征仅驻地面进程内存。

### 联测与判据

部署端从 `deploy` 读取两份特征权重，六路旧核和 R99 保持。两路各取一次既有 PAMF 浅层激活，分别计算两种地面特征核。R99、第 7 列 pamf_metric 和第 8 列 pamf_open 配对。后两列以该核在候选及同一竞争者上的偏相关扩展至 14 维，沿用当前支持内留位置、留设备与 OAS 判别，门限为零。闭集仍调用原 R88 neighbor，逐条使用已冻结的相同提名，比较各阶段 B 与 R99 控制。最小矩阵报告 AUROC、C、A、R、正确损失、H、两日、六景、条件 AUROC、20000 次设备配对区间、20 列共同错误与 56 条持续误收。四阶段总体和六种主要场景在同点 C、R 都达到 90%、正确损失 ≤2 个百分点后才扩验，开发分数不回流训练。训练用命令由下方总入口自动调度，分别为 `python -u -m experiments.pamf_ground.train pamf_metric` 及 `python -u -m experiments.pamf_ground.train pamf_open`。

### 运行约定

仅在已曝光 WiSig RX1-20，沿用 r02 的 p2_min_v1、VALIDATED_ONCE 及原四个 split，K=5，03/08 依次注册 6、11、16、26 台，03/15 和 03/23 共 1728 条查询，全部一条记录一份 practical。PAMF 三视图种子 2026092701、DURA R69、C8 与 r47 的 4448 字节参数表冻结，历史源端选择及物理角色沿用核准的同一 F0。地面 PAMF 如上训练。星上拒识和注册不接收地面 IQ、源样本或逐条特征。对同一份 practical 注册观测重新提取原始与 DURA 特征。查询从原冻结 practical 接收 IQ 重新提取双路特征，同一份查询特征按注册前缀逐条验证，无跨查询归一化或自适应。无跨查询统计，四阶段全名表冻结后关联 R88 提名，独立评分进程核对绑定后才使用真值。

OSR 为唯一执行方。提交 `04cfb60142d9e18939d40b74a8d3f62f2a7399e9`，N607 CVS-RFFI Python 3.10.19、NumPy 2.2.5，前端 FP32 TF32off，估计 FP64。CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase2-osr-continual-wisig-s2026092701-r124-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261226-phase2-osr-continual-wisig-s2026092701-r124`。N607 GPU 0、1 优先，0–7 共享预约，两路地面各 4608 MiB，随后 OSR 4096 MiB，各加 3072 MiB 余量，保护在跑任务。10 项针对性测试与本候选的独立 P0/P1 检查通过。地面和星上各在进程首步检查真实权重无查询前向。角色、版本、目录冲突、非有限结果或系统错误时停止本行。预期两个地面训练汇总、两份部署权重、四份状态和预测、288 行分组指标、逐设备明细及配对改判。

```sh
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:code /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.osr.launch configs/osr_named_ground.json
```

## 发布和执行

VERIFIED。发布包 745738 字节，两端 SHA256 一致，5a9a5d1cc2757fae981c8c207dd02938673f8b76e56f7d630a12594d772b6b92。远端目录和编译已核实。

VERIFIED。控制器 3276688。地面 pamf_metric 进程 3276708 在 GPU 0，启动前余量 17490 MiB；pamf_open 进程 3276711 在 GPU 1，余量 18387 MiB。均已核实当前发布目录、运行参数、GPU UUID 和真实权重无查询前向，日志由 553 增至 1391 字节。仅地面进程可读取合法的 L_s；V 单独在各自导出后作无更新诊断。共享预约 OSR-本次运行号.json。
