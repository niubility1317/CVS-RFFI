# NLM3 双侧全量三识别器复测

[矩阵](experiment.json) · [执行记录](events.jsonl) · [预登记主候选](../20261227-phase1-iq-peercycle-wisig-lora-m8-r01/report.md) · [开发面板](../20261227-phase1-iq-peercycle-wisig-lora-m8-r01/overview.md)

原主候选在已有曝光的开发面板受扰六景分别相对 BTL1 多判对 928 和 155 次。仅新预测冻结 NLM3，保留两侧独立权重与全部固定参数，原单包推理方法见开发矩阵。无新拟合、调参与改选。开发包与测试包有重叠。

WiSig 按论文 residual、post_sync、noeq，每景 126,000 个跨接收机包，另列 42,000 个同时跨日期包。LoRa Full 每景 30,000 包。按原 2026092701、02、03 三份 PAMF 与全部七景完整预测后，由无真值 CPU 进程合并。BTL1 复用 [MGC7 复测](../20261224-phase1-mgc7-full-wisig-lora-m4-r01/overview.md) 中相同顺序的第二列，PGT2 复用[原论文复测](../20261223-phase1-pgt2-paper-wisig-lora-m20-r01/report.md)。独立评分检查预测、物理顺序、种子和完整性。跨接收机合并六景的三识别器平均准确率每侧均达 85% 才判定成功。干净单列，另报 Macro-F1、场景、设备、日期、配对纠回和误伤及按接收机重采样区间。

代码 `f5430a3cbca94c084ad74903b13a4a1428a115b4`。CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-nlm3-full-wisig-lora-m4-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261227-phase1-nlm3-full-wisig-lora-m4-r01`。20 个任务、两侧各一组主模型及配对 BTL1。N607 4–7 优先、0–7 共享，OSR 先派。按同卡未兑现需求和实际显存复查，无查询检查 6100、9800 MiB。预测取实测预留峰值的 1.3 倍加 1600 MiB 与 2800、4000 MiB 中的较大值，另留 1536 MiB。先逐侧实权重无查询检查，按场景独立预测。为减少多次前向的调度开销，将预测批量由原 128 和 16 改为 WiSig 384 和 LoRa 48。单包算子、精度、原始物理顺序和测试范围保持。先在实权重无查询检查中覆盖实际批量，按单包测延迟，开发与全量重叠部分按实际预测核对改类。 发生输入错配、非有限值、技术失败、输出冲突或无法完成合法预测时停止新派发并保留产物。FP32，TF32 关闭。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase1-nlm3-full-wisig-lora-m4-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu nlm3_full.py > controller.log 2>&1 < /dev/null & echo $!
~~~

[双侧冻结推理包和接入说明](handoff.md)

## 启动读回

N607 VERIFIED。wisig 主权重、BTL1 与三份冻结 PAMF 的无查询冒烟通过。控制器 PID 2688149。已核对首批进程命令、目录、实际物理卡、显存及日志增长。 发布版本、单归档比对与远端编译已核实。启动时检查了 同期开集和闭集方向的共享登记，继续按既定主干版本执行 REC 全量评估。以下为首次并发快照。后续场景在共享锁下按可用显存补位。

| 任务 | PID | GPU | 已用 MiB | 日志字节 |
|---|---:|---:|---:|---:|
| wisig-predict-part0 | 2692164 | 7 | 790 | 463 |
| wisig-predict-part1 | 2692191 | 3 | 790 | 472 |
| wisig-predict-part2 | 2692270 | 3 | 790 | 471 |
| wisig-predict-part3 | 2692586 | 3 | 790 | 480 |
| wisig-predict-part4 | 2692601 | 6 | 790 | 478 |
| wisig-predict-part5 | 2692734 | 6 | 790 | 477 |
| wisig-predict-part6 | 2692875 | 3 | 790 | 477 |
