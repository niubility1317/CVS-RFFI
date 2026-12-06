# WiSig Main split 冻结 R69 实跑配对

复跑配置来自 `20261125-phase1-wisig-dura-estimated-main-m2-r01` 的归档发布，提交 `400260cbc1f9562c79f9f2f044dac4e6aa47bafc`。检查同一已登记 Main split 的 Full practical 和 Residual practical，每路线先报告 cross_rx 126,000 包和 cross_both 42,000 包，再按互斥物理 ID 合并为 168,000 包。每行用相同三份 Tri-SIG-TIME 冻结识别器、原默认头、相同类别和实收物理顺序，覆盖 clean 和六个 practical 景。使用已有常规视图作基准，额外强扰动视图仍保留原登记。

实跑原 DURA v1.0/R69 的 266,951 参数和默认图执行。该权重的源训练为两阶段从三阶段 R65 初始化的学生，E20/4,940 更新，监督含配对 clean IQ、0.05 倍多尺度谱损失和教师两阶段 IQ 蒸馏，后者权重从 1 降至 0.1。历史训练不读 TX 真值、识别器或目标。推理仅接当前 FP32 `[B,2,256]` 实收 IQ，原接收作用和方差由网络从 IQ 估计，两阶段各两次 CG，保留 `reuse=True, graph=True, native=False`。正式复跑读取原已登记接收 I/Q，新增拟合、门限和真值访问为零。来源见 [DURA v1.0](../../notes/docs/DURA_V1.md)。

运行先用 16 个合法源观测检查实际原 R69 和三个冻结 F，记录 R69 单窗口时延，再分四个分片重新计算直通与 R69。四个新分片和同次候选比较的四个常规冻结分片均完整、同 ID、同顺序后进入独立 CPU 评分。直通重跑与候选冻结时旁路的类别逐项一致才可配对。R69 与早期归档预测的漂移计数独立列出。最终对照用 R69 本次实跑的决定，候选用当前已经固定的 estimated 和 blind 两臂，权重、门限均保持源冻结值。评分报告每种子、逐接收机、逐景与两路合并的真实正确数和净纠错区间。

入口 `python -m experiments.pamf_unrolled_restore.wisig_r69_main_recheck publish`。N607 普通用户，按显卡实际负载与余量排序，优先空闲设备，最多两个本轮预测进程。每卡至少 12 GiB 空闲，冒烟取卡等待至多 30 分钟。检查点、来源、数值、矩阵闭合或物理配对失败时停止本轮相应下游并保留工件。预期 `smoke.json`、四份冻结回执、四份盲预测数组及独立 `scores.json`。既有任务独立运行。

## Release

- Verified code commit: 5690abc1c29cc7f28b0db893f56344d85820b5d1
- Local cwd: n607-project:/lora-dura-stage-supervision/standard_ce_baselines_20261010
- Remote cwd: parent archived release; remote Python: <host-home>/.conda/envs/CVS-RFFI/bin/python
- Remote run: n607-project:/runs/20261125-phase1-wisig-r69-fresh-main-m3-r01
- Launch: python -m experiments.pamf_unrolled_restore.wisig_r69_main_recheck publish --repo "n607-project:/lora-dura-stage-supervision/standard_ce_baselines_20261010" --output "project:/local_artifacts/20261125-phase1-wisig-r69-fresh-main-m3-r01/release" --context "project:/local_artifacts/20261125-phase1-wisig-dura-estimated-main-m2-r01/context.json" --ssh-config <current-direct-ssh-config>
- Parent archived commit and four prediction closures were rechecked before launch.

## 启动验证与常规盲预测诊断

- N607 独立读回为 VERIFIED。远端提交号与本地一致，发布包校验和远程编译通过。控制进程 PID 4080834 存活，CWD 与运行入口吻合。Full 的 cross_rx 和 cross_both worker 已分别占用 GPU 0 和 GPU 3。
- 真实权重检查使用 16 个合法源包，目标访问为 0。R69 单包恢复中位时延为 4.7199 ms，包含 R69 恢复，识别器另外执行。
- 父运行的四份常规预测已冻结。每条路线合并 cross_rx 与 cross_both 后，每候选在六景 1,008,000 次受扰观测中仅激活 50 次。三种子合计，Full 两臂各改变 55 次类别，Residual 的 estimated 和 blind 分别改变 54 和 55 次类别。由此可知六景均值相对同包直通的正向上限约为 0.00182 个百分点。两路线各有 2 个 clean 包触发，三种子最终类别逐项等于直通。
- 上述诊断只比对已固定的类别与门控次数，未连接真实标签。候选正式准确率和与实跑 R69 的差值等待冻结矩阵的独立评分。
