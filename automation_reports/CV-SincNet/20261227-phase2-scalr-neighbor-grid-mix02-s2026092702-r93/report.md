# R88 支持预算与新类数量矩阵 · P02/P03 MIX02

- run_id：`20261227-phase2-scalr-neighbor-grid-mix02-s2026092702-r93`
- group_id：`phase2-scalr-budgets`；类别：`cvs`；阶段：`Phase2-B-C`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- REPLACED。本组未启动，无预测或评分。由 [20261227-phase2-scalr-neighbor-grid-mix02-s2026092702-r94](../20261227-phase2-scalr-neighbor-grid-mix02-s2026092702-r94/report.md) 以实测显存估计接替，模型、预算、支持序列、预测与评分口径保持。

## 目的与对照

R88-P2 在 WiSig P02/P03 MIX02 的接收机 2-1、20-1、7-14、7-7、8-8 运行 40 条独立注册链。每类 K 为 1、5、10、20，B 注册 6 类，C 依次累计增加 2、5、10、20 类。各自使用原划分自然补集，R42 限同胶囊、同种子、同支持和同查询。终点反向注册只用当时已授权的 20 个新类，重排输出列后配对。K=5 复用原 B 与原路径 0→5→10→20 终点作为对照，原路径为 `20261227-phase2-scalr-neighbor-mix02-s2026092702-r89`。全表报告，无择优、调参或择行重跑。

K=5 用原 R88。K=10、20 各类按物理顺序切成 2、4 个互斥五样本块，独立注册后等权平均原分数。K=1 为单样本扩展，条件核回归、无类内白化、七视图等权，沿用 R70 固定带宽 0.08、共享与旧类相位图、等距标签和 R88 同样本近邻竞争。没有复制支持。仅闭集，不启用拒识。报告新旧宏召回、调和均值 H、宏 F1、最差类、旧损 B−C 及其分解、历史保持与遗忘、配对翻转、成本及顺序差异。

## 执行与权限

执行提交 `9be1c8fa26c15ecd93a935358a6b0247a250b78a`。已核对 p2_min_v1、VALIDATED_ONCE、胶囊与划分。冻结三视图 PAMF E50/11100 原默认头和 R42 原始投影，模型种子 2026092702，F0 源端 6300/56700/27000。上游桥含历史源配对，仅调用原始投影。仅 S0Q0，不运行 DURA，不读恢复结果。每步仅拟合当前支持，查询逐条等价、无拟合，全部预测固定后独立评分。已暴露研发基准。

N607 工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261227-phase2-scalr-neighbor-grid-mix02-s2026092702-r93-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261227-phase2-scalr-neighbor-grid-mix02-s2026092702-r93`。GPU 2、3 优先，0 至 7 按显存补位，开集优先。预计每行 2500 MiB，另留 3072 MiB。已通过 35 项针对性测试及本候选一次独立审查。真实权重无查询探测后继续，系统性错误停止新派发，健康任务保留。每行生成注册增量、fits、complete、各阶段预测及终点反序预测，整组输出 predictions_complete 和独立 results。

```text
env CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_phase2_practical.scalr_shared_run launch --config configs/pamf_phase2_scalr_fresh_neighbor_grid_20261227.json
```
