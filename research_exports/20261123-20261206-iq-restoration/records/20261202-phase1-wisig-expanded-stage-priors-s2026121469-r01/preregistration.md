# WiSig 冻结原前端与补充源 IQ 训练

## 方法与来源

独立实验 `20261202-phase1-wisig-expanded-stage-priors-s2026121469-r01`，代码 `f4cb911715eaba913a402b25f86aadb6c0caa645`。共同恢复骨架沿用双侧短回波、实增益和三阶段展开先验。LoRa 保留已冻结七景通过的原生 8,192 点 R07 短回波臂，WiSig 仍以原生 float32 [B,2,256] 接入。WiSig 固定原 R02、R07 和实增益，从合法同契约原始 R17 初始化先验，重训现有条件头和三段先验，并训练 4 个已定义短回波剂量。同契约原始候选来自 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02；R69 DURA v1.0 和两项既有正式候选只用于冻结后评估。Clean 保护和推理选路沿用前一回合的固定规则。

保留已授权的 6,480 个 WiSig 源 U 包、15 个接收机／日期组、每组 432 包。以前一轮训练 seed 2026120619、批量 30、600 步重训，原有同包 Clean 和两个 Practical 及冻结 Tri-SIG-TIME SSL F0 原默认头的 Clean 软分布授权不变。冻结识别器经过恢复后的合法源 IQ 反传，覆盖 54,000 个波形。附加 6,480 个通过同一合法来源审计且与原银行不重叠的源 U 包，复用 20261202-phase1-wisig-expanded-joint-action-s2026121349-r01 的新源同包配对。附加分支种子 2026121469，批量 12，每个训练步加入 Practical 双视图的均值／较坏项、低权重 Clean 重建和原 stationary MAP 先验中心约束，总权重 0.25。附加批次共 7,200 个包次，仅读取 IQ，附加识别器与伪标签访问为零。两套源 U 真实 TX 标签、源 V、目标 IQ、目标标签及目标统计均不参与训练和权重选择，固定使用第 600 步的权重。

## 实测与预登记判据

沿用上一轮登记的 WiSig Main 14-7（index-2，seed 2026121449）600 个相同物理包，测试 Clean 和 Practical 低郊区。该组与旧 seed 2026121051 的指定面板互斥，已在上一轮独立评分；整个接收机的历史正式结果已有曝光。匹配对照为直通、DURA v1.0、实增益、原 R17、之前全量软身份读出，以及同原 600 步训练预算、无附加源 IQ 的短回波与软身份版。最后一项只在预测阶段加载，训练不继承其权重。同权重关闭短回波和关闭 Clean 保护分别作诊断。冻结整个两景矩阵后，独立在 CPU 连接真值并记录逐包改对／改错、固定两半、2,000 次配对自助区间、逐 TX 和日期。

全量晋级要求相对 DURA 和实增益在低郊区分别净多判对至少 6 包，两个固定半区均净多判对至少 2 包，对两个对照的 Clean 均最多净少 1 包。另记录相对同预算版本的差异。达到晋级线后，以同一冻结权重测试全部 WiSig Main 168,000 个包及七景，另报排除开发样本的敏感性。技术停止条件为本 run 系统性数值故障、数据契约失败、显卡或预测完整性失败。保留权重、日志和所有负结果。

## 执行

N607 普通账户，GPU 1，启动前需至少 8,192 MiB 可用。工作目录 `n607-project:/releases/20261202-phase1-wisig-expanded-stage-priors-s2026121469-r01-release`，固定输出 `n607-project:/runs/20261202-phase1-wisig-expanded-stage-priors-s2026121469-r01`，本地输入与检索目录 `project:/local_artifacts/20261202-phase1-wisig-expanded-stage-priors-s2026121469-r01`。执行 `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_iq_supplement_run dispatch n607-project:/releases/20261202-phase1-wisig-expanded-stage-priors-s2026121469-r01-release/runtime.json`。发布时进行一次归档 SHA 核对与远端编译。真实权重无查询 smoke 后启动训练。观察本 run 的 PID、命令、CWD、GPU 和日志。产物包括源计数、拟合过程和冻结权重、消融、源批量 1 延迟、两景冻结预测和独立评分。
