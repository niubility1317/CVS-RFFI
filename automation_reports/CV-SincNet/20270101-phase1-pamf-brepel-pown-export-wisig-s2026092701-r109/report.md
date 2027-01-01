# PAMF 边界与虚拟身份联合实验冻结模型 R109

- run_id：`20270101-phase1-pamf-brepel-pown-export-wisig-s2026092701-r109`
- group_id：`phase1-pamf-open-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED

## 目的与对照

原 E50 和全部八份 R108 学生 的原生与专用开集读出，固定首种子，验证 CPU 和 CUDA。

## 发布前方案

本次封装原 E50 和 [R108 的完整八个单元](../20270101-phase1-pamf-brepel-pown-wisig-m8-r108/report.md)，种子 2026092701。所有单元分别做原生与 1% 开集联测，模型和读出已由训练方案预定。原权重为同一 WiSig 主划分 3ff8f4b7e85b5608f5b45350aa18081499a7ef1d 的三视图 E50 学生，共 11100 步。E75 从此原版完整学生独立分叉，原头和骨干联合更新 5550 步，物理数据角色一致。已逐份检查完整继承、U 真值隐藏、训练期目标读取为零和默认头未另训。沿用 R69 接口，保留批量维度、原分类头与可微输入。

L_s 仅用于检查 E50 阈值及推理实现。一个独立 L 包用于跟踪导出，每接收机日期单元每设备取一条，共 90 条，分成 1、5、84 三个批次复核。原生 160 维特征、单位化开集 160 维特征和原六类头 logits 与未打包实现配对。E50 的开集输出为原特征单位化，E75 采用固定 1% 正交读出。另计算开集向量与固定线性方向的内积对输入的导数。原六类提名一致、每类输出最大绝对误差不超过 0.0002，输入梯度相对二范数误差不超过 0.001，参数、L 阈值和模型保持冻结。预测后独立核对误差和文件。CPU 与 cuda:0 分开导出。对外只交付推理文件与聚合说明，不含逐包地面样本和源特征。没有 U、V、目标、恢复或下游状态访问。

代码 `78ce292d0d7d112efb2c21d3f00ed34b704dfa24`。N607 CVS-RFFI 单线程 FP32、TF32 off，CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20270101-phase1-pamf-brepel-pown-export-wisig-s2026092701-r109-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20270101-phase1-pamf-brepel-pown-export-wisig-s2026092701-r109`。0 至 7 号卡按共享声明和空闲显存派发一组，预留 2304 + 1280 MiB。独立 P0/P1 与协议负例检查通过。首步原 E50 无查询 smoke，组内预测全部固定再独立 CPU 评分。遇非法角色或来源、非有限、缺失数据和评分故障时停止新派发，保留已有产物及其他任务。单组完成即结束。

```
env PAMF_EXTENSION_COMMIT=78ce292d0d7d112efb2c21d3f00ed34b704dfa24 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.:code /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_open_ground.launch configs/pamf_transfer_109.json
```

预期每组 freeze、18 个推理模型文件、predicted、complete，整组状态及配对分析。

## 启动核实

VERIFIED 归档、编译和原 E50 首步无查询检查通过。调度 2122172，worker 2122226 在 GPU 6 运行，父进程、工作目录、参数和显存通过读回，日志从 76 增至 6773 字节。

## 评分结果

**VERIFIED。** 全部 9 份权重各导出 CPU 和 CUDA 两份独立文件，共 18 份。每份在 1、5、84 三种批大小上比对推理和输入梯度。默认分类提名全部一致。原生特征、核验特征和原头 logits 最大绝对差分别为 1.431e-06、2.272e-07、3.338e-06，输入梯度最大相对误差 1.445e-06，满足原有部署核对要求。所有检查只读取合法源 L 和冻结权重，无训练、无 U/V/目标访问。推理模型只在本地与 N607 保存。

[重放核对](results/metrics.csv) · [读出及标签](results/metadata.json)
