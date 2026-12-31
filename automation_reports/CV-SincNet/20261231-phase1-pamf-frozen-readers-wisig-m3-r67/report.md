# PAMF 独立冻结推理模型与输入梯度复现 R67

- run_id：`20261231-phase1-pamf-frozen-readers-wisig-m3-r67`
- group_id：`phase1-pamf-open-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：FAILED

## 目的与对照

按源域顺序选用 pOwn54，保留 bound18 及原版 E50。各提供对应的 CPU 和 CUDA 只读模型。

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

依据 [R63 的预设源顺序](../20261231-phase1-pamf-protected-repeats-wisig-m12-r63/results/qualified.csv)，固定 pOwn54 作为当前开发候选，另保留 R59/R60 的 bound18 和未续训 E50。配对三个种子。原始 E50 是同一主划分、完整六类原头的三视图 PAMF。两个 E75 均从同种子 E50 续训 25 轮并原头联合更新，逐项加载核实来源与合同。R66 和 R65 均不改变本次版本和阈值。这里只验证可移植性，保留原默认方法。此包可以用于后续合法的离线联调。

L_s 仅用于检查 E50 阈值及推理实现。一个独立 L 包用于跟踪导出，每接收机日期单元每设备取一条，共 90 条，分成 1、5、84 三个批次复核。原生 160 维特征、单位化开集 160 维特征和原六类头 logits 与未打包实现配对。E50 的开集输出为原特征单位化，E75 采用固定 1% 正交读出。另计算开集向量与固定线性方向的内积对输入的导数。原六类提名一致、每类输出最大绝对误差不超过 0.0002，输入梯度相对二范数误差不超过 0.001，参数、L 阈值和模型保持冻结。预测后独立核对误差和文件。CPU 与 cuda:0 分开导出。对外只交付推理文件与聚合说明，不含逐包地面样本和源特征。没有 U、V、目标、恢复或下游状态访问。

代码 `f7731f1ef0c7f27fb68a1cdf24ce2af5911ea48b`。N607 CVS-RFFI 单线程 FP32、TF32 off，CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20261231-phase1-pamf-frozen-readers-wisig-m3-r67-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261231-phase1-pamf-frozen-readers-wisig-m3-r67`。0 至 7 号卡按共享声明和空闲显存派发三组，每组预留 2304 + 1280 MiB。独立 P0/P1 与协议负例检查通过。首步原 E50 无查询 smoke，组内预测全部固定再独立 CPU 评分。遇非法角色或来源、非有限、缺失数据和评分故障时停止新派发，保留已有产物及其他任务。三组完成即结束。

```
env PAMF_EXTENSION_COMMIT=f7731f1ef0c7f27fb68a1cdf24ce2af5911ea48b OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.:code /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_open_ground.launch configs/pamf_transfer_67.json
```

预期每组 freeze、6 个推理模型文件、predicted、complete，整组状态及配对分析。

## 启动核实

VERIFIED 调度 PID 3725360，按种子顺序 3725392/3、3725397/4、3725402/7。归档单次核对和远端编译通过，核实 CWD、父进程、命令、实际 GPU 和日志从 223 字节增至 23093 字节。原始 E50 无查询检查均通过。

## 导出失败

FAILED 三个 E50.cuda.pt 的三个时序分支均在 torch.expand 中保留字面常量 [4,-1,-1]，无法与多包任务的 4×批量 时间窗拼接。单包跟踪使用 Python len 固化了长度。三份产物均未完成批量复核。已根据 PID、父进程、CWD、完整命令和各自三个固定维度表达式只停止 3725392、3725397、3725402。调度完整记为 3 行失败、0 行已评分、队列 IDLE。其他任务不变，无训练、V 或目标访问。保留旧产物，转到 20261231-phase1-pamf-dynamic-readers-wisig-m3-r68。
