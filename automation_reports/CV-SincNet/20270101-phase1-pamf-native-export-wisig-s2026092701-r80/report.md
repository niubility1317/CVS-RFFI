# PAMF 全量虚拟身份与原生拒识冻结模型 R80

- run_id：`20270101-phase1-pamf-native-export-wisig-s2026092701-r80`
- group_id：`phase1-pamf-open-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED

## 目的与对照

原 E50、fullRandG 和 joint54 的原生与专用开集读出，固定首种子，验证 CPU 和 CUDA。

## 发布前方案

本次只封装原 E50、fullRandG 与 joint54 的首种子 2026092701。按 [R79 已登记筛选](../20270101-phase1-pamf-native-roster-wisig-m10-r79/results/metrics.csv)，R75 fullRandG 是指定的源对照，R77 joint54 是唯一通过联合条件的续训版本。两者均按原生与 1% 读出接入后续单独登记的联测。原权重为同一 WiSig 主划分 3ff8f4b7e85b5608f5b45350aa18081499a7ef1d 的三视图 E50 学生，共 11100 步。两份 E75 均从此原版完整学生独立分叉，原头和骨干联合更新 5550 步，物理数据角色一致。已逐份检查完整继承、U 真值隐藏、训练期目标读取为零和默认头未另训。沿用 R69 接口，保留批量维度、原分类头与可微输入。

L_s 仅用于检查 E50 阈值及推理实现。一个独立 L 包用于跟踪导出，每接收机日期单元每设备取一条，共 90 条，分成 1、5、84 三个批次复核。原生 160 维特征、单位化开集 160 维特征和原六类头 logits 与未打包实现配对。E50 的开集输出为原特征单位化，E75 采用固定 1% 正交读出。另计算开集向量与固定线性方向的内积对输入的导数。原六类提名一致、每类输出最大绝对误差不超过 0.0002，输入梯度相对二范数误差不超过 0.001，参数、L 阈值和模型保持冻结。预测后独立核对误差和文件。CPU 与 cuda:0 分开导出。对外只交付推理文件与聚合说明，不含逐包地面样本和源特征。没有 U、V、目标、恢复或下游状态访问。

代码 `badf0c0190fc55002f75f3afa1be3b2431c4bc73`。N607 CVS-RFFI 单线程 FP32、TF32 off，CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20270101-phase1-pamf-native-export-wisig-s2026092701-r80-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20270101-phase1-pamf-native-export-wisig-s2026092701-r80`。0 至 7 号卡按共享声明和空闲显存派发一组，预留 2304 + 1280 MiB。独立 P0/P1 与协议负例检查通过。首步原 E50 无查询 smoke，组内预测全部固定再独立 CPU 评分。遇非法角色或来源、非有限、缺失数据和评分故障时停止新派发，保留已有产物及其他任务。单组完成即结束。

```
env PAMF_EXTENSION_COMMIT=badf0c0190fc55002f75f3afa1be3b2431c4bc73 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.:code /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_open_ground.launch configs/pamf_transfer_80.json
```

预期每组 freeze、6 个推理模型文件、predicted、complete，整组状态及配对分析。

## 启动核实

VERIFIED N607 归档一致且编译通过，调度 1331928、GPU 6 进程 1331946。已分别核实 PID、CWD 和完整命令，显存 394 至 488 MiB，日志从 73 至 6372 字节，原 E50 无查询检查通过。

## 评分结果

VERIFIED。三个冻结模型均分别完成 CPU 及 CUDA 的单包与批量推理、输入梯度和分类头核对。核对批量为 1、5、84。六个导出文件最大原生误差 1.43e-06，最大开集向量误差 2.09e-07，最大 logits 误差 2.38e-06，输入梯度最大相对误差 7.2e-07。

逐模型来源和开集判据见 [R75](../20261231-phase1-pamf-virtual-nearest-wisig-m8-r75/report.md)、[R77](../20270101-phase1-pamf-native-rejection-wisig-m8-r77/report.md) 和 [R79](../20270101-phase1-pamf-native-roster-wisig-m10-r79/report.md)。推理包仅供工程复现，不更改默认 PAMF。六类源端标签及相应阈值见[元数据](results/metadata.json)，实际误差见[逐项核对](results/metrics.csv)。

本地推理包位于 `E:/type10-7/local_artifacts/20270101-phase1-pamf-native-export-wisig-s2026092701-r80/PAMF_readers_R80.zip`。每个模型按自己的读出方式重建注册和核验状态。
