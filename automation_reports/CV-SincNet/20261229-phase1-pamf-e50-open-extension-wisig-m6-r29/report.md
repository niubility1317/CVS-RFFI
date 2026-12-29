# PAMF 原版 E50 续训三轮与六种开集强化对照 r29

- run_id：`20261229-phase1-pamf-e50-open-extension-wisig-m6-r29`
- group_id：`phase1-pamf-open-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：FAILED（技术失败）

## 目的与对照

从同一完整 E50 权重独立微调至 E53，保留完整 REPL 与默认头，地面开集和原目标七景逐行评分。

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

按[原版续训约定](../../../docs/goals/PAMF_OPEN_E50_CONTINUE_20261229.md)，本批六行都从 [PAMF 原始发布](../20261027-phase1-pamf-repl-shuffled-views-m16-r02/results_analysis.md) 的 main_split-repl-shuffled_time-3view-s2026092701/source/final_ssdg.pth 严格载入完整学生。基线见 [R28 原版表](../20261229-phase1-pamf-original-e50-wisig-m8-r28/report.md)。原权重不覆盖。首种子由既定顺序确定。原始提交 3ff8f4b7e85b5608f5b45350aa18081499a7ef1d，原始 20+10+20 共 11100 步。已核实来源、E50 及三段物理合同，目标访问、U 真值读取、另训头均为零。沿用 WiSig F0，源 RX 1/3/4/6/8，日 1/2/3，L 6300、U 56700 隐藏真值、V 27000 只评。严格加载实际六类、三视图与默认头，固定局部重排 0/5/3/6/2/1/4/7，160 维，232993 参数。

各自全模型微调 3 轮，每轮 222 步，追加 666 步，共 11766 步。已核实父权重包含优化器状态；本批沿用原分段策略，显式重置 AdamW，CENTER_UNITS、权重衰减 0.0001、原裁剪上限 5，学习率 0.00002 逐轮余弦至 0.000001。保留原 REPL 的 L/U 联合、原生 As 真实标签 CE 与 As KL0、配对 KL、跨接收机对比、当前学生 0.95 硬伪标签、U 权重 6、六次 U 学生前向、MixStyle、梯度保护、联合特征对比和接收机外推。没有 EMA、另训头或旧四类训练模型。每轮 U 预计 56700 次，报告实际接受量。

在原始 E50 冻结学生上，从 L 的 15 个训练单元每台顺序划分 14 组、每组 5 条，单位化后平均再归一化。每步轮换一组。复用原训练器每步已生成的 64 条有标签 As 与同包 raw，固定参考来自另外四台接收机的另外两天，共 8 组。额外前向使用同一学生的可导推理态，保留默认联合训练。在八组参考中分别计算本机分数 g、五台异机最高分 b。父模型 L 同机分数第 5 百分位为 t。P 为 softplus(24(t−g)) 的均值，N 为 softplus(24(b−t)) 的均值。新增项纳入有标签目标后再执行原 U 梯度保护。

| 版本 | 额外目标 |
|---|---|
| repl | 无，原配方续训对照 |
| clean | 0.05 × 原始记录的 (P+N) |
| pull | 0.05 × As 的 P |
| repel | 0.05 × As 的 N |
| joint | 0.05 × As 的 (P+N) |
| balanced | 原始和 As 各 0.025 × (P+N) |

固定 E53 学生重新加载且仅用自身 L 标定。源 V 复用 R28 的六类临时遮蔽 15 对、120 个跨接收机跨日方向，clean 全量和 6 个 practical 各 1800 条。检验 joint 相对原版和 repl 的六景平均 S 均至少提高 1 个百分点，六景平均 OSCR 和 clean S、六类 clean 准确率分别下降至多 1 个百分点，六景平均正确损失增加至多 1 个百分点。按相同口径列全部结果，不按目标排名或调参。

原目标域按每行预先固定的 E53 进入原发布的两个人群、七景直接识别，cross_rx 126000 和 cross_both 42000，按原物理 ID 和已经验证的固定 IQ 窗口。目标 RX 0/2/5/7/9/10/11。每行源 V 和两组目标的所有预测都写完后，仅独立评分进程按物理 ID 打开真值。分别报告准确率、Macro-F1、每景合并结果及相对同种子 E50 的差异。目标结果只用于独立测试，保持与原公开基准的比较范围。目标没有参与后续选择或调整。

执行版本 4a021fab086bfd989e5bfe4af990e0e3dad781ec，N607 用户环境 CVS-RFFI、FP32，工作目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261229-phase1-pamf-e50-open-extension-wisig-m6-r29-release，输出 /home/szu2070436088/2510044040/CV-SincNet/runs/20261229-phase1-pamf-e50-open-extension-wisig-m6-r29，日志 run.log。GPU 0 至 7 按共享预约与可用显存调度。已通过 57 项聚焦检查和一次独立 P0/P1 审查，各行首步原始真实权重在合法 L 上无查询前向。角色、版本、路径、输出冲突或执行和评分故障停止新派发，运行中任务及产物保留。逐行预期文件和种子见 experiment.json。

```sh
env PAMF_EXTENSION_COMMIT=4a021fab086bfd989e5bfe4af990e0e3dad781ec OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.:code /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_open_ground.launch configs/pamf_transfer_29.json
```

## 启动核实

VERIFIED。归档 69787 字节，单次 SHA 比对一致、远端编译通过。控制器 868987，六进程 PID 869005、869010、869015、869020、869025、869030 分别在 GPU 7、4、5、3、6、0。实际 CWD、命令及显存匹配，日志达 42131 字节并核实 6 行实际载入原始三视图学生，合法 L 无查询检查通过。27 秒时训练逐步日志已写至 171 至 182 步。

## 失败归档

FAILED。六行加载了原版 E50，但推理目录默认训练器未调用原始有标签挂钩。CRIC 与 U 实际曝光均为 0，预算检查终止，未生成目标预测或评分。不复用本批任何权重。

[逐行计数](failure.json)。修复后的 R30 重新从原版已发布 E50 起步，恢复原训练依赖优先顺序。
