# PAMF 原生特征开集对照冻结导出 R173

- run_id：`20270102-phase1-pamf-switch-export-wisig-s2026092701-r173`
- group_id：`phase1-pamf-open-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED

## 目的与对照

原 E50 和 R172 的全部八个固定学生，原生读出，种子 2026092701。只复核 CPU 与 CUDA 前向和输入梯度。

## 发布前方案

本次封装原 E50 和 [R172 的完整八个单元](../20270102-phase1-pamf-matched-switch-wisig-m8-r172/report.md)，种子 2026092701。所有单元均用原生读出联测，冻结教师只在地面训练时使用，导出时不含教师，模型和读出已由训练方案预定。原权重为同一 WiSig 主划分 3ff8f4b7e85b5608f5b45350aa18081499a7ef1d 的三视图 E50 学生，共 11100 步。E75 从此原版完整学生独立分叉，原头和骨干联合更新 5550 步，物理数据角色一致。已逐份检查完整继承、U 真值隐藏、训练期目标读取为零和默认头未另训。沿用 R69 接口，保留批量维度、原分类头与可微输入。

L_s 仅用于检查 E50 阈值及推理实现。一个独立 L 包用于跟踪导出，每接收机日期单元每设备取一条，共 90 条，分成 1、5、84 三个批次复核。原生 160 维特征、单位化开集 160 维特征和原六类头 logits 与未打包实现配对。E50 的开集输出为原特征单位化，E75 同样输出归一化原生特征。另计算开集向量与固定线性方向的内积对输入的导数。原六类提名一致、每类输出最大绝对误差不超过 0.0002，输入梯度相对二范数误差不超过 0.001，参数、L 阈值和模型保持冻结。预测后独立核对误差和文件。CPU 与 cuda:0 分开导出。对外只交付推理文件与聚合说明，不含逐包地面样本和源特征。没有 U、V、目标、恢复或下游状态访问。



封存状态、模型信息、每个推理文件、独立复核结果和运行日志分别保留。

执行版本 `90a598a6297cb9f1b61c1b90861b970a8fd112e4`，N607 CVS-RFFI、FP32、TF32 关闭。CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20270102-phase1-pamf-switch-export-wisig-s2026092701-r173-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20270102-phase1-pamf-switch-export-wisig-s2026092701-r173`，登记见 [experiment.json](experiment.json)。资源策略为 0..7 free capacity under shared lock, peak 2304 MiB plus 1280 MiB and outstanding claims。PID、显存与日志另行记录。已执行对应的协议负例测试和一次独立 P0/P1 检查。第一步进行真实冻结权重无查询核对，通过后直接执行。禁止新建覆盖目录、改动其他任务或按成绩提前停机。遇数据权限、来源、非有限数、相同技术故障或无法生成合法评分时停止新派发，保留已有输出和其他任务。

```text
env PAMF_EXTENSION_COMMIT=90a598a6297cb9f1b61c1b90861b970a8fd112e4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.:code /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_open_ground.launch configs/pamf_transfer_173.json
```

## 启动核实

VERIFIED 发布归档比对及 N607 编译通过。调度 2913602，命令、CWD、GPU、父子关系及日志增长通过。实际权重无查询核对 1 份，当前 1/1 行已有启动记录。本次核实的模型、PID、显卡、已用显存和日志字节数如下。

| 模型 | PID | GPU | MiB | 日志起始 | 复核时 |
|---|---:|---:|---:|---:|---:|
| reader_s2026092701 | 2913650 | 1 | 376 | 76 | 8662 |

## 评分结果

**VERIFIED。** 全部 9 份权重各导出 CPU 和 CUDA 两份独立文件，共 18 份。每份在 1、5、84 三种批大小上比对推理和输入梯度。默认分类提名全部一致。原生特征、核验特征和原头 logits 最大绝对差分别为 1.907e-06、2.086e-07、3.815e-06，输入梯度最大相对误差 1.021e-06，满足原有部署核对要求。所有检查只读取合法源 L 和冻结权重，无训练、无 U/V/目标访问。推理模型只在本地与 N607 保存。

[重放核对](results/metrics.csv) · [读出及标签](results/metadata.json)
