# 同包接收算子分量与求解传递反事实

- run_id：`20261206-diagnostic-source-v-action-components-lora-wisig-s2026120541-r109`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：FAILED。WiSig 三景预测已冻结。

## 目的与对照

固定 R105 及真实模拟附加噪声，隔离传播随时间变化、共轭镜像和求解压力的影响。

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

## 预登记接收算子分量对照

两侧分别固定自己的 R105 forward_adjoint 及原默认识别器。以 R105/R106 原物理面板按 R101 的选包规则取每侧 120 包，三景均逐点复现原 IQ。在权重 0.7／CG2 和 12／CG12 两组条件，各算子读出都扣除相同的精确模拟附加噪声。四种算子依次为学习算子、精确算子仅平稳化传播核、精确算子仅去掉共轭镜像、完整精确算子。平稳化先沿时间对传播核取均值，保留原时变主复增益与镜像系数、边界和时延。算子同步进入展开的残差、正向和伴随。报告同包改对、误改、逐 RX 正确数，以及在同一完整精确算子下计算的各阶段求解前后拟合误差。R106 五条同包判决须逐条复现。预测阶段不连接源真值，两个数据集的三景预测全部固定后独立 CPU truth-last。本实验仅用于机理诊断，无训练或正式目标访问。

## 发布核实

VERIFIED。代码提交 `970b8495dd75e0ba679adbff408316790b1f5607`，归档传输校验和远端编译通过。控制器 PID 331495 及 LoRa GPU2／PID 331594 的进程、工作目录、命令和显存均独立读回。WiSig GPU3／PID 331593 的启动记录与三景冻结产物一致，读取进程细节时 WiSig 已退出。两侧真实权重无目标数据检查、15 项针对性测试与独立审查通过，N607 的张量转数组使用兼容路径并通过定向复核。

## 技术停止

FAILED。LoRa Clean 120 包已通过。之后源仿真返回的规范 IQ 是 complex128，原转换按 complex64 重解释，受扰探针时间维从 8,192 加倍，模型拒绝输入。WiSig 三景 120 包预测已冻结。评分进程未启动，目标读取为零。原输出保留，R110 在独立根目录显式转换复数类型并补跑 LoRa，复用已冻结 WiSig。
