# 设备对方向上的同机波动与动态重估 · R88 联测

- run_id：`20261226-phase2-osr-continual-wisig-s2026092701-r121`
- group_id：`phase2-osr-continual-wisig`；类别：`cvs`；阶段：`Phase2-OSR-development`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（已核对独立评分、逐条改判和成本）

## 联测结论

逐对估计的方向方差有明显差异，删去一个登记位置后估计也明显变化。末轮相对共享方差和 R99 均未获得稳定排序增益，固定未知误收从 R99 的 121 条增加到 130 条。

[跨轮对照](../../../docs/OSR_R88_DEVELOPMENT.html) · [本轮交互](compare.html) · [各场景](results/metrics.csv) · [设备](results/devices.csv) · [改判](results/pairs.csv) · [按设备重采样](results/paired_bootstrap.csv) · [固定组](results/fixed_panel.csv) · [注册风险](results/roles.csv) · [相同误收数](results/matched_counts.csv) · [开闭](results/openings.csv) · [新增提名](results/claims.csv) · [条件排序](results/triage.csv) · [成本](results/status.json) · [候选改判](results/named.csv) · [同名比较](results/claimed_pairs.csv) · [相对 R99 区间](results/reference_bootstrap.csv) · [设备配对 AUROC](results/auroc_paired.csv) · [逐台排除](results/jackknife.csv) · [分数组合限制](results/dominance.csv) · [注册和提名分解](results/nomination_transition.csv) · [提名新旧](results/nominee_age.csv) · [相对同轮对照的 AUROC](results/auroc_ablation.csv) · [误收率 0 至 10% 的积分](results/low_far.csv) · [提名变更与同名重开](results/nominee_switch.csv) · [八种判定的共同错误](results/common_errors.csv) · [单项证据 AUROC](results/physical.csv) · [更换身份提名的上界](results/name_bounds.csv) · [全名拒绝的证据拆分](results/common_offset.csv) · [支持内设备对方差](results/projection.csv) · [中心连线响应与提名](results/plane_update.csv)

|已注册|已知接收|正确接收|未知拒识|开集 H|AUROC|正确损失|R67 H|
|---:|---:|---:|---:|---:|---:|---:|---:|
|6|84.72%|79.17%|55.35%|65.15%|82.31%|7.99 pp|59.16%|
|11|71.78%|61.36%|64.25%|62.77%|75.98%|11.17 pp|54.97%|
|16|68.10%|55.86%|68.54%|61.55%|76.13%|15.36 pp|57.74%|
|26|66.59%|49.92%|72.92%|59.27%|76.17%|14.66 pp|58.33%|

### 各方法的 AUROC

|拒识方法|6 台|11 台|16 台|26 台|
|---|---:|---:|---:|---:|
|quartet|86.79%|78.78%|78.02%|70.05%|
|peak_event|86.79%|79.51%|79.18%|73.49%|
|weighted|84.84%|77.82%|77.54%|71.95%|
|pa_event|83.81%|71.99%|74.95%|76.70%|
|exact_offset|83.87%|72.62%|74.75%|77.31%|
|linear_link|82.17%|74.89%|75.82%|76.59%|
|pooled_spread|82.35%|75.67%|75.90%|76.41%|
|pair_spread（主版）|82.31%|75.98%|76.13%|76.17%|

已知和未知分别按设备等权，同分计半。主表统计所有已知，提名正确时的条件 AUROC 另见[条件排序](results/triage.csv)。


末轮比 R67 多接对 16 条，同时多拒掉 55 条正确提名。拦下 59 条已知错认，新增 1 条已知错认。纠回 53 条未知误收，新增 14 条未知误收。三批先拒后接对比例为 31.25%、33.75%、20.42%。末轮近邻拒识 72.92%，最弱未知设备 11-20 拒对 13/48。03/15 与 03/23 的 H 为 62.05% 与 56.47%，低仰角城市为 47.97%。当前为 WiSig RX1-20 单接收机、单种子、固定顺序 5-shot 开发记录。P0 未过，其他接收机、支持预算与独立复验仍待开展。

### 注册资料上的估计稳定性

|已注册|设备对数|方向方差 P10、P50、P90|本对方差贡献中位数|去掉本对后与原值的中位比|五折变异系数中位数|
|---:|---:|---|---:|---:|---:|
|6|15|0.00245、0.00584、0.01544|44.62%|0.831|27.43%|
|11|55|0.00107、0.00362、0.01094|31.34%|0.839|33.21%|
|16|120|0.00114、0.00271、0.00874|21.19%|0.901|35.07%|
|26|325|0.00133、0.00285、0.00931|12.60%|0.947|33.96%|

用支持内每包的显式投影偏差再求平方和，复现预测模块的核方差。去掉本对诊断只删除这两台对方差的贡献，中心连线保持原值。五折变异系数则逐位置移除每台一包，重新计算方向和方差。末轮两台占 7.69% 的设备数，方差贡献的第 90 百分位为 31.08%，留包方差变异系数的第 90 百分位为 65.12%。方向差异与估计噪声同时存在。

### 真名覆盖和真实排序

末轮跨日真名位于所有中心分界面的同机侧的有 502 条，R120 的逐支持边界为 592 条。两种中心尺度下的符号完全相同。R88 提名正确组中有 471/806 条的最邻近中心为真名。其余 335 条仍有 208 条正确通过。已知错认组中只有 31/442 条以真名为最近中心。对于未知，最近中心与 R88 一致时通过 78/182 条，二者不一致时通过 52/298 条。

只看 R88 提名处的新增响应，逐方向和共享尺度 AUROC 分别为 59.12%、58.54%。融合后主版相对共享尺度的 AUROC 差 −0.240 个百分点，95% 设备配对区间 [−0.774，+0.247]。相对 R99 差 −0.412 个百分点，区间 [−1.882，+1.053]。误收率 0 至 10% 的平均正确接收率为主版 27.50%、共享 27.52%、R99 28.11%。主版两日的 AUROC 为 79.29%、73.02%，低仰角城市 69.09%。正确与错误提名两组对未知的条件 AUROC 为 83.16% 和 63.44%。

### 边界与错误变化

相对 R99 末轮挽回 15 条正确提名，丢失 19 条。已知错认拦回 4 条，新增 16 条。未知拦回 5 条，新增 14 条。八列共同误收拦回 5/103 条，共同误拒纠回 0/122 条，原共同接对的已知损失 8 条，原共同拒对的未知多误收 3 条。372 条已知在所有名字下都被拒，260 条共用分及最强逐名分均负。

三次扩库旧名原始响应分别有 372、4162、13429 项升高，后者占 27648 项的 48.57%。固定未知误收数依次为 171、132、130、130 条。最后一步同名时重开 12 条、关闭 13 条。末批设备对固定未知的 AUROC 从 55.53% 经只更新库的 62.06% 到更新提名后的 70.03%。297 条提名正确中，98 条先拒后接对、87 条此前就已放行、112 条新注册后被拒。末轮近邻拒识 72.92%，近邻被接入本批 2.08%。

只调整方差分母会改变置信程度，无法改变最近中心的归属。后续检验逐包异机比较的连续均值和次序统计，避免只按一个极值或一个中心决定方向。

### 复现

VERIFIED。独立入口 `experiments.osr.named_projected.Membership`，候选验证主列 pair_spread。原 verify_one 仍独立预判，verify_claim 按指定注册名选择。已核对四阶段 R67 判定位、无提名原版、候选表和绑定列。状态 6199236、11361248、16524460、26846572 字节。末轮支持提取 0.980 秒，拟合 8.327 秒。合成单包中位 303.72 ms、P95 317.05 ms。GPU 峰值预留 1618 MiB。末轮 1728 条决策耗时 8.088 秒，两路特征从同份 practical 观测重新提取，决策耗时只计生成完整验证表，不含前端及后续按名取列。合成单包计时已包含按名取列，不含 R88 计算。

独立评分后从发布目录用同一 Python 和配置路径经标准输入执行 `tools/osr_fixed_panel.py`、`tools/osr_registered_risks.py`、`tools/osr_equal_error_budget.py`、`tools/osr_plane_update.py`、`tools/osr_name_bounds.py`、`tools/osr_common_offset.py`、`tools/osr_residual_errors.py`、`tools/osr_physical_field.py`、`tools/osr_named_diagnostic.py`、`tools/osr_claimed_pairs.py`、`tools/osr_omit_unknown.py`（载入 `tools/osr_equal_error_budget.py` 的 crossing）、`tools/osr_r88_dominance.py`（载入 `tools/osr_dominance.py` 函数）、`tools/osr_auc_pairs.py`（配置后追加 `76 89 91 99`）、`tools/osr_nomination_transition.py`（配置后追加 `89 90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 121`）、`tools/osr_nominee_age.py`、`tools/osr_low_far.py`、`tools/osr_nominee_switch.py`。同轮消融的 AUROC 在 `osr_auc_pairs.py` 原命令后追加 `--control-arm pooled_spread`。相对 R99 的区间在重采样命令末尾追加 linear_link。方向方差分解用 `tools/osr_pair_spread.py`，参数为本轮 `osr` 状态目录。成对重采样 20000 次用 `tools/osr_growth_bootstrap.py <结果目录> pair_spread`，种子 20261227。核对 288 项单轮选择和 20988 项跨轮选择。

## 事前登记

本轮回到全 practical，固定用户指定的 R88 主方法。已查 SCALR r94 预算矩阵、REC 第 46 轮与 OSR r120，本轮沿用原版 `7b9fa1594d96b9d6394f2f081669e4c3a7d52959`，复用 [R88 联测](../20261227-phase2-osr-clean-r88-wisig-s2026092701-r01/report.md)中 practical 侧四个阶段的冻结身份提名。S0Q0 不经 DURA。OSR 仍独立处理同一份观测的接收和 DURA 特征，单独出分，冻结全名评分表后按设备名和不透明 ID 关联。只对 R88 真实支持的路径计分。

### 将同机波动沿设备对方向分解

[R120](../20261226-phase2-osr-continual-wisig-s2026092701-r120/report.md) 中最近同机支持方向在登记留包时覆盖 86/130 条，跨日真名方向为 592/1248 条。R88 和六核最近邻不一致时仍有 141 条已知被正确接收。为降低单条支持的随机摆动，改用中心。参考 [Mika 等的核 Fisher 判别分析](https://people.engr.tamu.edu/rgutier/web_courses/csce666_s20/mika1999kernelLDA.pdf)，检验不同中心连线上的同机投影方差是否有用。此处核空间各条方向由设备中心差给定，只估计方向尺度。

六核等权，当前 n 台、每台 k 包。中心 μₐ，vₐᵦ=μₐ−μᵦ，lₐᵦ=‖vₐᵦ‖²。各包相对本机中心的偏差 eᵢⱼ，定义 Vₐᵦ=Σᵢⱼ ⟨eᵢⱼ,vₐᵦ⟩²/[n(k−1)]，单位方向的方差为 Vₐᵦ/lₐᵦ。给定 q，dₐ=‖q−μₐ‖²，tₐᵦ=(dᵦ−dₐ)lₐᵦ/[2(lₐᵦ+dₐ)]。设备 a 的新响应为 min_{b≠a} tₐᵦ/√(tₐᵦ²+Vₐᵦ)，重合中心按中性约束。用核矩阵求所有内积。该方差估计使用当期全部设备，包括形成方向的两台，可能受到这两台的过大影响，事后诊断删去两者的变化。

### 矩阵及判据

第 6 列 R99。第 7 列 pooled_spread 在所有非退化的中心连线对单位方差等权取均值，再乘各自 lₐᵦ。第 8 列主版 pair_spread 使用逐设备对方差。两列用相同中心、径向衰减、竞争者和原全局 R67，分别加入 R99 的 12 维证据。模拟每个留位置、留设备的支持折时重建核、中心、方差与竞争者。新设备到达后仅凭新库更新所有统计，允许原始旧名响应因方差变化升降。单条查询独立判定，禁用查询拟合、定阈值、挑权重或选模型。

报告登记方向方差分布、典型旧名变动、同名重开与正确提名的保留。比较正确和错认两组条件排序、误收率 0 至 10% 区间、固定未知、六种主要场景和两日期，主表为四阶段 C、A、R、H、正确损失、AUROC。与 R99 和同轮对照做 20000 次设备配对重采样。四阶段整体和六个主要场景均通过同点 C、R ≥90%、损失 ≤2 个百分点才扩矩阵。

### 运行约定

仅在已曝光 WiSig RX1-20，沿用 r02 的 p2_min_v1、VALIDATED_ONCE 及原四个 split，K=5，03/08 依次注册 6、11、16、26 台，03/15 和 03/23 共 1728 条查询，全部一条记录一份 practical。PAMF 三视图种子 2026092701、DURA R69、C8 与 r47 的 4448 字节参数表冻结，历史源端选择及物理角色沿用核准的同一 F0。无新增地面原始 IQ、逐条源特征或源拟合。对同一份 practical 注册观测重新提取原始与 DURA 特征。查询从原冻结 practical 接收 IQ 重新提取双路特征，同一份查询特征按注册前缀逐条验证，无跨查询归一化或自适应。无跨查询统计，四阶段全名表冻结后关联 R88 提名，独立评分进程核对绑定后才使用真值。

OSR 为唯一执行方。提交 `3f3637fa94273d891b2584a7042f5bc355326d36`，N607 CVS-RFFI Python 3.10.19、NumPy 2.2.5，前端 FP32 TF32off，估计 FP64。CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase2-osr-continual-wisig-s2026092701-r121-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261226-phase2-osr-continual-wisig-s2026092701-r121`。N607 GPU 0、1 优先，0–7 共享预约，4096 MiB 加 3072 MiB 余量，保护在跑任务。10 项针对性测试与本候选的独立 P0/P1 检查通过。真实权重无查询检查在预测进程首步。角色、版本、目录冲突、非有限结果或系统错误时停止本行。预期四份状态和预测、288 行分组指标、逐设备明细及配对改判。

```sh
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:code /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.osr.launch configs/osr_named_projected.json
```

## 发布和执行

VERIFIED。发布包 737724 字节，两端 SHA256 一致，15ccaf75a0705aa8d8cf0c7ffeefdfc9e991c895cf52389ec88b089bff80965f。远端目录和编译已核实。

VERIFIED。控制器 3213095，子进程 3213106，GPU 0 启动空闲 17490 MiB，预留 4096 MiB。实际命令和工作目录一致，日志从 282 增至 764 字节，真实权重无查询检查通过。
