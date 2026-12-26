# R32 原观测独立复验 R31 历史排名保护

- run_id：`20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r32`
- group_id：`phase2-scalr-independent`；类别：`cvs`；阶段：`Phase2-B-C`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- FAILED。调度器 1426261 在物理 GPU 2、3 启动进程 1426280、1426409。实际 S0Q0 命令、工作目录、两份 NO_QUERY_SMOKE_PASS 和失败日志已核实。第四种子固定 K1_rule 为 signature_identity、nearest、0.5、single。旧 fit_B 在读取真实 B 支持时无条件只接受 all。两行均自动失败，调度、进程及预约已释放。仅留下两份工作日志，未读查询、未评分。原目录保留。

## 原观测独立复验预登记

执行提交 `e36d575ca3357e747c55dbb63e58ab18ad029826`，配置 `configs/pamf_phase2_scalr_confirm_prefix_20261226.json`。由 [R31](../20261226-phase2-scalr-prefix-mix03-s2026092701-r31/report.md) 的原观测开发 P0 触发，冻结原主版和所有系数。仅 S0Q0。原始单条星地受扰 received IQ 经冻结 PAMF、原观测源投影、本接收机域适应和闭集判别，拒识关闭。无恢复网络、无恢复状态。核对 OSR r16 和 REC 第 29 轮，保持双方独立。

**两个单元。** P02 与 P03，MIX06，接收机 2-1，种子 2026092704。各池从 30 条旧类支持开始，经 55、80 到 130 条，末轮自然查询补集 26,306 和 26,303 条，共 52,609 条。相对 R31 开发面板，物理记录、接收机、模型种子和混合任务均不同。两池共用同一接收机，不能外推为两台独立接收机。原 R42 存在历史测量。仅读取匹配的原 R42 和 A0/Q0 对照。各单元独立重建全部注册状态，未接入研发或其他复验状态。

**来源。** p2_min_v1、VALIDATED_ONCE、capsule 与 split 最小句柄匹配。三日五源三视图 REPL 从零 20 再续 10、20，累计 E50/11100，L/U/V 为 6,300、56,700、27,000，核对实际角色与 R42 原 F0 合同一致，无训练目标、U 真值或另训头。第四种子原预冻结 C4/C8 桥选择合格，目标、查询访问均为零，保留 K1_rule 岭值 0.01。源桥有历史配对来源，运行只调用 raw 投影。

**矩阵及判据。** 每阶段同支持十项读出，B 另引用 A0。重建 R13 parallel、R25 pressure、R28 wave_old 和 wave、四个仅波形的互补身份留出以及 R31 prefix。B 使用 2.5 倍初始六类得分与波形联合局部得分相加，C 以四分之一 R28 加四分之三联合证据，保持历史任意两列分差。仅判定主版。各单元先按身份宏召回算 H，再两单元等权。末轮 H 较 R42 ≥+1 个百分点且高于 R13，三批比 R13 均 ≥−0.5 个百分点，B 到末轮旧类损失 ≤8 个百分点，旧类与历史新增相邻正确保持分别 ≥95%、≥90%。共享域增益另按留出身份 ≥+1 个百分点与本批 ≥−0.5 个百分点判断。通过独立 P0 后再扩展原观测预算与注册顺序，失败停止该版扩展。禁止根据此处成绩调参、替换主版和选择性重跑。

**执行。** N607，CWD `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r32-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r32`。2、3 优先，0–7 按共享锁、实时余量和开集优先调度。峰值 2500 MiB，余量 3072 MiB。4 项聚焦测试和一次独立 P0/P1 检查通过。真权重无查询检查后继续，系统故障停止新派发。两行预测全部固定后独立评分，保留 local、resample、pressure、wave、fits、complete 与 results。包含单条端到端预热 2 次和计时 10 次。

```text
env CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_phase2_practical.scalr_shared_run launch --config configs/pamf_phase2_scalr_confirm_prefix_20261226.json
```

## 同矩阵恢复

本机用第四种子原字段复现。R13 多样本专家的带宽一直固定为全部异类样本对，本次只为多样本允许第四种子合法的单样本配置名称。4 条与 5 条输入均逐值复原，单条原限制保持。见 [新运行 R33](../20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r33/report.md)，旧根未更改。
