# PAMF E75 独立模拟设备的双向注册与近邻拒识 R64

- run_id：`20261231-phase1-pamf-analytic-membership-wisig-m8-r64`
- group_id：`phase1-pamf-open-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：FAILED

## 目的与对照

保持三种子验证的 bound18 源侧配方，加入同一模拟查询换库及相对距离监督。绝对与相对两种排序都对照同族角色错配。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 发布前方案

保持三种子验证的 bound18 源侧配方，加入同一模拟查询换库及相对距离监督。绝对与相对两种排序都对照同族角色错配。 复用 [R44 的数据权限、原始权重核验及虚拟设备定义](../20261229-phase1-pamf-e75-long-open-wisig-m8-r44/report.md)。

按[原版续训约定](../../../docs/goals/PAMF_OPEN_E50_CONTINUE_20261229.md)，本批八行都从 [PAMF 原始发布](../20261027-phase1-pamf-repl-shuffled-views-m16-r02/results_analysis.md) 的 main_split-repl-shuffled_time-3view-s2026092701/source/final_ssdg.pth 严格载入完整学生。基线见 [R28 原版表](../20261229-phase1-pamf-original-e50-wisig-m8-r28/report.md)。原权重不覆盖。首种子由既定顺序确定。原始提交 3ff8f4b7e85b5608f5b45350aa18081499a7ef1d，原始 20+10+20 共 11100 步。已核实来源、E50 及三段物理合同，目标访问、U 真值读取、另训头均为零。沿用 WiSig F0，源 RX 1/3/4/6/8，日 1/2/3，L 6300、U 56700 隐藏真值、V 27000 只评。严格加载实际六类、三视图与默认头，固定局部重排 0/5/3/6/2/1/4/7，160 维，232993 参数。

各自全模型微调 25 轮，每轮 222 步，追加 5550 步，共 16650 步。已核实父权重包含优化器状态；本批沿用原分段策略，显式重置 AdamW，CENTER_UNITS、权重衰减 0.0001、原裁剪上限 5，学习率 0.00002 逐轮余弦至 0.000001。保留原 REPL 的 L/U 联合、原生 As 真实标签 CE 与 As KL0、配对 KL、跨接收机对比、当前学生 0.95 硬伪标签、U 权重 6、六次 U 学生前向、MixStyle、梯度保护、联合特征对比和接收机外推。没有 EMA、另训头或旧四类训练模型。每轮 U 预计 56700 次，报告实际接受量。


原始六类 E50 首种子直接续训 25 轮。所有版本保留 [R59 的 bound18](../20261231-phase1-pamf-prechannel-membership-wisig-m8-r59/report.md) 及 [R60](../20261231-phase1-pamf-membership-repeats-wisig-m8-r60/report.md) 已验证的相同源配置。每步先从 L 取得 432 个先加身份、后过信道的虚拟反例，72 个再作为注册查询，换库排序与阈值权重均为 0.018。沿用原始 48 条真实辅助输入、42 条教师任务和联合 REPL。与 R57 相同的额外分析模拟参数仅用于合成训练，原始训练身份和此次 2160 个身份均与评估硬件种子分开。不使用 R62 面板决定本轮机制、权重和复验规则。

### 独立模拟反例

每步使用 R57 固定 15 组中按原乱序排列的前 10 组，选择两套同族互补的 6 台设备建库，每台 5 个支持，使用另一接收机的 36 条独立查询。先用已注册的本机中心，再以同族另一台替换该位置，另五个位置不动。两套库交换角色，每组 12 条查询各作一次已知和一次同族未知，其他 24 条对两套库均为未知。每步 600 个新支持、120 个近邻、240 个其他库外查询，按不同输入计 360 条，合计 1998000 条次。加上原来 432 个 L 反例，合计 4395600 个反例条次，约为 2394300 个 WiSig 训练输入的 183.6%。每个近邻查询的两种角色不重复计曝光，原教师的 6 个额外反例另计。

两种排序都用相同的 g 与 u，即本机和替换后最强库内分数。普通损失为 softplus(80(u−g+0.01))，相对损失为 softplus(4((u−g)/(2−g−u)+0.1))，分母下限为 0.0001。权重的 80% 用于近邻，20% 用于每个已知对所有其他家族查询在该库的最高分。gateRel54 额外按 L 的每轮阈值加两侧软惩罚。bad 只交换同族两台的独立查询，支持、其他 24 条查询和每步样本集合保持一致。训练信号与模拟前的 clean 参考不改变 V 验证和目标域的真实记录。

| 版本 | 排序权重 | 相对距离 | 标定权重 | 交换 |
|---|---:|---:|---:|---:|
| raw18_e75 | 0.018 | 0 | 0 | 0 |
| raw54_e75 | 0.054 | 0 | 0 | 0 |
| raw162_e75 | 0.162 | 0 | 0 | 0 |
| badRaw54_e75 | 0.054 | 0 | 0 | 1 |
| rel54_e75 | 0.054 | 1 | 0 | 0 |
| rel162_e75 | 0.162 | 1 | 0 | 0 |
| badRel54_e75 | 0.054 | 1 | 0 | 1 |
| gateRel54_e75 | 0.054 | 1 | 0.018 | 0 |


主检验为 raw54 对 badRaw54，rel54 对 badRel54。已有 108 台独立模拟开发设备的同族 AUROC、OSCR 和同一查询换库成功均应高于相应错配对照。扩展要求以上三个指标对 R59 的首种子 bound18 分别至少提高 1、1、0.5 个百分点，模拟 R 和 A 各最多低 1 个百分点。R58 before 干净参考下的虚拟与真实换库、混合库 AUROC 和同景地面 S 对 bound18 均最多低 1 个百分点。交换标签的行不参与扩大。独立模拟和真实条件代理分别报告。

开发设备来自三个已使用的独立仿真种子，每种 36 台。地面 V 六台留二属于已见身份代理。校准仅用 L。固定每行 E75 后，逐行全七景原始分类预测，cross_rx 126000 和 cross_both 42000，完成后独立真值评分。报告每景准确率、宏 F1 和分组结果。目标分数仅报告，Phase2、PAGR 和 OSR 全部隔离。无目标反馈调参、重排或重跑。

执行代码 `cc9e7c1fbc1f797f9ef94d3429392d824449c154`，N607 CVS-RFFI FP32、TF32 off，CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20261231-phase1-pamf-analytic-membership-wisig-m8-r64-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261231-phase1-pamf-analytic-membership-wisig-m8-r64`。GPU 0 至 7 按共享锁检查预留 7936+1408 MiB 和已有申领。单一调度。已做协议负测和独立 P0/P1 定点复核，启动先行真实权重无查询 smoke，通过即继续。数据角色、继承、非有限值、输出冲突、训练失败或评分失败停止新派发。用户已明确继续研发，本批按固定轮次结束。无科学分数早停。

```
env PAMF_EXTENSION_COMMIT=cc9e7c1fbc1f797f9ef94d3429392d824449c154 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.:code /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_open_ground.launch configs/pamf_transfer_64.json
```

产物为各行 source、freeze、全视图预测、独立评分、旧库与 before 换库评分、virtual_scores、complete 及总 status。汇总至 results。

## 启动结果

FAILED 调度 PID 3449092，raw18_e75 为唯一已启动行，PID 3478443，GPU 0。日志 LIVE 核实父进程、命令、CWD、GPU，日志从 58 字节增至 14640 字节。原始 E50 无查询检查和 6 个 WiSig 代理场景、60 个独立模拟设备池均已完成。第一次训练更新的额外 960 条分析合成输入前向中发生显存不足，当时仅剩 87.56 MiB。无 REPL_UPDATE、无训练完成权重、无 V 或目标预测。调度停止新派发并已退出。保留此根目录，用 20261231-phase1-pamf-analytic-membership-wisig-m8-r65 另行按原矩阵、角色和预算运行，改变激活内存策略与显存预留。
