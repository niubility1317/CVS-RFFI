# PAMF 对真实 WiSig 注册库的拒识与交换角色验证 R51

- run_id：`20261230-phase1-pamf-real-gallery-audit-m3-r51`
- group_id：`phase1-pamf-open-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：FAILED

## 目的与对照

冻结 R50 八行与 E50、REPL、p60b，在 V 上比较两种参考、四种注册角色和真实临时留二。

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

R50 训练期间固定首个模型种子和全部 11 个待测模型。原版 E50、R44 同预算 REPL、R46 p60b、R50 所有行。加载前核对相同 F0 角色、原始训练 20+10+20 和独立追加 25 轮的来源。原六类头、权重、阈值均冻结。各行原目标按原流程独立评分，直接引用，不重复访问。本次评估不访问 U、目标、历史恢复器、OSR 和 Phase2。

用真实 WiSig 六台建库时，库外反例能否被拒绝是主问题。同时核对模型是否仅把合成波形当成应拒绝的信号。原版 E50 和 REPL 使用 native，p60b 与 R50 使用各自的 1% 正交读出。阈值来自原冻结的 L。V 每单元每台前 5 条为真实注册参考，5 至 19 为查询，20 至 109 为新代理波形的供体。沿用历史 V 物理顺序及原始观察窗。重新核实已发布真实记录的 ID。clean 诊断对齐到相同数量。每种 practical 分同景和干净参考，两种参考使用同一组查询。

代理设备由单一 V 生成，无 L 反例、U、目标和后续拒识规则反馈。新生成 90 个硬件配置，6 个亲本各 15 个。使用 V 公共频点、发射机平均偏移和留出的包残差。各接收机日期内的 540 个残差无放回分配到 90 台各 6 包，硬件方向、供体、角色分配种子分别为 2026123051、2026123151、2026123251。新身份采用相同生成族，因此须配合独立模拟器和真实临时留二结果解读。新代理与训练虚拟设备的配置和物理供体均不相交。每种输入的所有预测落盘后由独立 CPU 进程评分。

- real 为六台真实设备建库，六台虚拟设备为未知。reverse 交换二者。proxy 的已知未知均是虚拟设备，比较相邻两组六台同亲本配置。
- mixed 为三台真实和三台虚拟建库，另外六台为未知，互补角色各一次。每种任务都跨接收机与日期，共 120 个有序方向。每方向 15 组六台。各自核对 S、AUROC、OSCR、未知拒识 R、已知正确接收 A、分类正确被拒和六选一正确率。held2 单独复算四台真实已知与两台临时留出。
- 主比较为同景和干净参考两组，real 六景等权均值。R50 数量假设先按同批 mix0 同一参考的 R 至少增加 1 个百分点、AUROC 增加判断。另要求 held2 的 S 和 A 各最多下降 1 个百分点。角色交换若出现大幅损失，单列为合成来源偏差。不得只按 R 宣称提升。R50 原有开集和模拟门槛保持。

代码 `08eed45621926d498e55e92ab00a2658a58624c8`，N607 CVS-RFFI，FP32、TF32 off，CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20261230-phase1-pamf-real-gallery-audit-m3-r51-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261230-phase1-pamf-real-gallery-audit-m3-r51`。GPU 0 至 7 分配三个预测组，按共享锁与 6144+3072 MiB 显存预留。独立 P0/P1 与协议测试通过，原始 E50 无查询 smoke 为首步。遇来源、角色、非有限、输出、预测、评分错误停止新派发，保留其他进程和产物。三组评估全部完成后结束。

```
env PAMF_EXTENSION_COMMIT=08eed45621926d498e55e92ab00a2658a58624c8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.:code /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_open_ground.launch configs/pamf_transfer_51.json
```

预期各组 freeze、每个模型的虚拟特征、predicted、complete、总状态及 results 配对表。

启动前核对 R50 已完成 8 行，首种子权重均来自同一原始 E50，来源与物理角色一致，追加 5550 步，无 U 标签、目标训练和独立换头。R44、R46 与原版配对证据沿用各自原始归档。

## 启动结果

FAILED 调度模块访问不存在的 gallery_audit.ROWS。调度 PID 2135889 已退出，无 started.json、训练行、GPU 申领或预测，远端仅保留 run.log。修复后按原矩阵转到 20261230-phase1-pamf-real-gallery-audit-m3-r52。
