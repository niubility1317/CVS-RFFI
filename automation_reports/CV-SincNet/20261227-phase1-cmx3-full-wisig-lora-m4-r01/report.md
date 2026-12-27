# CMX3 双侧全量三识别器复测

[矩阵](experiment.json) · [执行记录](events.jsonl) · [预登记主候选](../20261227-phase1-iq-cycleblend-wisig-lora-m8-r01/report.md) · [开发面板](../20261227-phase1-iq-cycleblend-wisig-lora-m8-r01/overview.md)

原主候选在已有曝光的开发面板受扰六景分别相对 BTL1 多判对 929 和 123 次。仅新预测冻结 CMX3，保留两侧独立权重与全部固定参数，原单包推理方法见开发矩阵。无新拟合、调参与改选。开发包与测试包有重叠。

WiSig 按论文 residual、post_sync、noeq，每景 126,000 个跨接收机包，另列 42,000 个同时跨日期包。LoRa Full 每景 30,000 包。按原 2026092701、02、03 三份 PAMF 与全部七景完整预测后，由无真值 CPU 进程合并。BTL1 复用 [MGC7 复测](../20261224-phase1-mgc7-full-wisig-lora-m4-r01/overview.md) 中相同顺序的第二列，PGT2 复用[原论文复测](../20261223-phase1-pgt2-paper-wisig-lora-m20-r01/report.md)。独立评分检查预测、物理顺序、种子和完整性。跨接收机合并六景的三识别器平均准确率每侧均达 85% 才判定成功。干净单列，另报 Macro-F1、场景、设备、日期、配对纠回和误伤及按接收机重采样区间。

代码 `c1593150daad0ee81d670841cfee2878f3d80461`。CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-cmx3-full-wisig-lora-m4-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261227-phase1-cmx3-full-wisig-lora-m4-r01`。20 个任务、两侧各一组主模型及配对 BTL1。N607 4–7 优先、0–7 共享，开集优先，已查 OSR R60、SCALR R81。双侧实权重无查询检查预留 6100、9800 MiB。预测按实测预留显存峰值的 1.3 倍加 1800 MiB，分别至少 3900、5400 MiB。扣除在跑任务未体现的预留后再留 1536 MiB。每侧独立并行七景。 发生输入错配、非有限值、技术失败、输出冲突或无法完成合法预测时停止新派发并保留产物。FP32，TF32 关闭。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-cmx3-full-wisig-lora-m4-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu cmx3_full.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。双侧主权重、BTL1 与三份冻结 PAMF 的无查询冒烟通过。控制器 PID 2564851。已核对首批进程命令、目录、实际物理卡、显存及日志增长。 发布版本、单归档比对与远端编译已核实。启动时检查了 同期开集和闭集方向的共享登记，继续按既定主干版本执行 REC 全量评估。以下为首次并发快照。后续场景在共享锁下按可用显存补位。

| 任务 | PID | GPU | 已用 MiB | 日志字节 |
|---|---:|---:|---:|---:|
| lora-predict-part0 | 2565450 | 7 | 1338 | 458 |
| lora-predict-part1 | 2565464 | 3 | 1338 | 467 |
| lora-predict-part2 | 2565477 | 5 | 1338 | 466 |
| lora-predict-part3 | 2565554 | 6 | 1338 | 475 |
| lora-predict-part4 | 2565631 | 7 | 1338 | 473 |
| lora-predict-part5 | 2565709 | 2 | 1338 | 472 |
| lora-predict-part6 | 2565791 | 3 | 1338 | 472 |
| wisig-predict-part0 | 2565936 | 0 | 760 | 463 |
| wisig-predict-part1 | 2566018 | 1 | 760 | 472 |
| wisig-predict-part2 | 2566102 | 6 | 760 | 471 |
| wisig-predict-part3 | 2566183 | 4 | 760 | 480 |
| wisig-predict-part4 | 2566262 | 5 | 760 | 478 |
| wisig-predict-part5 | 2566436 | 0 | 760 | 477 |
| wisig-predict-part6 | 2566455 | 7 | 760 | 477 |

[CMX3 双侧独立推理包、接入代码与 Phase2 适用范围](handoff.md)

## WiSig 已完成的独立评分

全量跨接收机六景共 2,268,000 次判断。CMX3 正确 1,834,445 次，准确率 80.88382%，较 BTL1 高 0.84757 个百分点。还需净增 93,355 次达到 85%。七台接收机中四台有净增，按接收机整组重采样的 95% 描述区间为 −0.1263 至 +2.0689 个百分点。跨接收机且跨日的六景准确率为 77.26270%，较 BTL1 高 0.77765 个百分点。

| PAMF 种子 | 跨接收机六景 | 对 BTL1 净正确变化 | 跨接收机且跨日六景 | 对 BTL1 净正确变化 |
|---|---:|---:|---:|---:|
| 2026092701 | 80.7385% | +3,463 | 76.9742% | +1,410 |
| 2026092702 | 81.4385% | +6,803 | 77.3159% | +1,953 |
| 2026092703 | 80.4745% | +8,957 | 77.4980% | +2,516 |

跨接收机六个受扰场景均有净增，合计纠回 37,500 次，误伤 18,277 次，干净净增 138 次。收益在设备间分布不均。发射机 1 净增 24,809 次，其余五台合计净损 5,586 次。最弱发射机 3 为 50.39%，净损 4,017 次。接收机 14-7、20-1 分别净增 11,973、7,777 次。跨日期子集干净准确率由 83.24444% 降至 83.03016%。以上为冻结性能记录，未用于后续拟合或选择。

[按读出](wisig/per_seed.csv) · [按场景](wisig/paired.csv) · [设备与日期](wisig/subgroups.csv)

## 完成记录

N607 VERIFIED。CMX3 的 WiSig、LoRa 全量跨接收机受扰六景分别为 80.88382% 和 78.17704%。尚未达到双侧 85% 的 P0 性能目标。[全量报告](overview.md)
