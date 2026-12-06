# 扩充合法源 U 后的 R07 和实增益 DURA 先验联合训练

LoRa 7,680 包和 WiSig 12,960 包的扩容源拟合、N607 盲预测及独立真值评分均已核实，执行状态 **VERIFIED**。LoRa 低城区 54.17%，比实增益净少 68 包。WiSig 低郊区 71.67%，比 DURA 净少 76 包。两侧均未晋级完整七景。

## 固定历史风险面板

继续使用 LoRa N210-2 的 Clean 与低城区、WiSig 14-7 的 Clean 与低郊区。每个接收机沿用 600 个确切物理包和两视图配对，保留历史曝光记录。LoRa 原生 8,192 点 Full、WiSig 原生 2×256 Residual、原冻结 W24 和 Tri-SIG-TIME SSL 默认头保持同口径。登记的全部预测封存后，由独立 CPU 接入真值。 [历史同口径正式风险接收机](../20261202-phase1-lora-r17-prior-formal-s2026120581-r01/report.md)

| 接收机 | 读出 | Clean | Practical |
|---|---|---:|---:|
| LoRa N210-2 | 源扩容与 R07 联合训练 | 94.833% | 54.167% |
| LoRa N210-2 | 输入直通 | 96.000% | 50.000% |
| LoRa N210-2 | 匹配 DURA | 96.000% | 50.333% |
| LoRa N210-2 | 匹配实增益 | 95.167% | 65.500% |
| LoRa N210-2 | 原锚点 | 95.167% | 65.500% |
| LoRa N210-2 | 同权重关闭前端修正 | 94.833% | 52.167% |
| WiSig 14-7 | 源扩容与 R07 联合训练 | 78.000% | 71.667% |
| WiSig 14-7 | 输入直通 | 77.667% | 63.667% |
| WiSig 14-7 | 匹配 DURA | 78.000% | 84.333% |
| WiSig 14-7 | 匹配实增益 | 75.167% | 54.667% |
| WiSig 14-7 | 原锚点（完整 R17） | 77.167% | 73.833% |
| WiSig 14-7 | 同权重关闭前端修正 | 78.000% | 73.333% |

| 接收机 | 视图 | 对照 | 改对／改错／净变化 | 两半净变化 | 差值百分点 | 95% 配对区间百分点 |
|---|---|---|---:|---:|---:|---:|
| LoRa N210-2 | Clean | 输入直通 | 2／9／-7 | -3／-4 | -1.17 | -2.33 至 -0.17 |
| LoRa N210-2 | Clean | 匹配 DURA | 2／9／-7 | -3／-4 | -1.17 | -2.33 至 -0.17 |
| LoRa N210-2 | Clean | 匹配实增益 | 0／2／-2 | +0／-2 | -0.33 | -0.83 至 +0.00 |
| LoRa N210-2 | Clean | 原锚点 | 0／2／-2 | +0／-2 | -0.33 | -0.83 至 +0.00 |
| LoRa N210-2 | Clean | 同权重关闭前端修正 | 0／0／+0 | +0／+0 | +0.00 | +0.00 至 +0.00 |
| LoRa N210-2 | 低城区 | 输入直通 | 119／94／+25 | +3／+22 | +4.17 | -0.50 至 +9.00 |
| LoRa N210-2 | 低城区 | 匹配 DURA | 114／91／+23 | +2／+21 | +3.83 | -0.83 至 +8.50 |
| LoRa N210-2 | 低城区 | 匹配实增益 | 46／114／-68 | -34／-34 | -11.33 | -15.50 至 -7.50 |
| LoRa N210-2 | 低城区 | 原锚点 | 46／114／-68 | -34／-34 | -11.33 | -15.50 至 -7.50 |
| LoRa N210-2 | 低城区 | 同权重关闭前端修正 | 68／56／+12 | +11／+1 | +2.00 | -1.83 至 +5.67 |
| WiSig 14-7 | Clean | 输入直通 | 8／6／+2 | +5／-3 | +0.33 | -0.83 至 +1.50 |
| WiSig 14-7 | Clean | 匹配 DURA | 9／9／+0 | +2／-2 | +0.00 | -1.33 至 +1.34 |
| WiSig 14-7 | Clean | 匹配实增益 | 27／10／+17 | +4／+13 | +2.83 | +0.83 至 +4.83 |
| WiSig 14-7 | Clean | 原锚点 | 14／9／+5 | +5／+0 | +0.83 | -0.67 至 +2.50 |
| WiSig 14-7 | Clean | 同权重关闭前端修正 | 0／0／+0 | +0／+0 | +0.00 | +0.00 至 +0.00 |
| WiSig 14-7 | 低郊区 | 输入直通 | 99／51／+48 | +28／+20 | +8.00 | +4.00 至 +12.00 |
| WiSig 14-7 | 低郊区 | 匹配 DURA | 13／89／-76 | -39／-37 | -12.67 | -15.67 至 -9.50 |
| WiSig 14-7 | 低郊区 | 匹配实增益 | 134／32／+102 | +57／+45 | +17.00 | +12.83 至 +21.00 |
| WiSig 14-7 | 低郊区 | 原锚点 | 14／27／-13 | -7／-6 | -2.17 | -4.17 至 -0.16 |
| WiSig 14-7 | 低郊区 | 同权重关闭前端修正 | 16／26／-10 | -4／-6 | -1.67 | -3.83 至 +0.50 |

LoRa Clean 比本面板最高对照少 7 包，比实增益少 2 包。WiSig Clean 与 DURA 同为 78.00%，同包各改对和改错 9 包。困难场景要求对每个登记对照净增至少 6 包，并且两个固定半区各增至少 2 包，Clean 最多净少 1 包。两侧未通过困难场景判据。

LoRa 低城区相对实增益的损失集中在 TX 8、TX 9 和 TX 2，分别少 17／62、16／62、12／53 包。TX 7 多 12／62 包。LoRa 原始测试档无逐包日期。WiSig 低郊区较 DURA 的主要退化在 TX 1（−48／116）与 TX 3（−23／111），四个日期组均下降，其中 3 月 1 日少 23／155 包。完整分组见独立评分。

## 扩容数据、联合结构和训练

保持历史验证过的物理角色及原生输入。LoRa 在原 3,840 个源 U 包外加入 3,840 个新 U 包，每个源接收机新增 768 个。WiSig 在原 6,480 个源 U 包外加入 6,480 个新 U 包，每个接收机会话新增 432 个。新增样本和原缓存物理 ID 无交集。每个受扰视图在原六个 Practical 场景均衡，LoRa 每景 640 包，WiSig 每景 1,080 包，按两次固定采样与配对 Clean 留档。原缓存按需读取三个 IQ 张量。训练未使用已存识别输出、源 TX、源 V、伪标签、识别器权重或任何目标 IQ 和统计。

新网络对合法原 R07 的 64 抽头核、逐点主与镜像作用、逐包方差添加有界且从零开始的修正，用真实实线性伴随进入正规方程。WiSig 另训练原 R02 粗输出的加性校正，并从合法 R17 unroll_unshared E20／4,940 步复制三段先验再拟合。LoRa 保留原生实增益锚点，三个先验从零拟合，保留八 chirp 相位约束和 10% 相对编辑上限。两侧共用按频带的正实观测权重、三段后验和每段两步 CG。原上游权重冻结，R69 仅作既有对照。低严重度用另训细节校正。

三阶段源波形损失、局部相位形状、同包一致性和频带精度均参与训练，新增 R07 的源观测投影权重 0.30，逐包方差监督 0.04。AdamW LoRa 批次 16、2 轮，WiSig 批次 96、6 轮。前端修改与源扩容同轮实现，跨轮差异没有单独分离这两个因素。同权重消融只关闭新前端修正，保留已拟合先验与观测频带权重。

| 接收机 | 总参数／训练参数 | 更新步数 | 准备／训练秒 | 训练峰值 GiB | B1 恢复中位／P95 ms | B1 恢复加识别中位／P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| LoRa N210-2 | 2,828,853／346,277 | 960 | 254.60／280.52 | 3.52 | 175.66／187.66 | 209.61／228.67 |
| WiSig 14-7 | 7,541,213／2,551,111 | 810 | 87.14／248.38 | 1.65 | 217.75／297.31 | 240.89／333.35 |

准备耗时包含本轮新源包的 Practical 渲染及固定前端观测预计算。B1 为筛查调用实测，包含同权重关闭修正的读出，4 次预热和 12 次测量。LoRa 用 N607 GPU 5，WiSig 用 GPU 1。

## 同权重前端修正的效果

LoRa 低城区打开前端修正后比关闭时净增 12 个正确包，95% 配对区间 −1.83 至 +5.67 个百分点，两半分别净增 11 和 1，仍输给实增益 68 包。WiSig 低郊区打开前端修正后净少 10 包，配对区间 −3.83 至 +0.50，两半均下降。与完整原 R17 比，WiSig 最终净少 13 包。LoRa 低城区相对锚点的编辑中位数达到 10% 上限，WiSig 相对 R17 为 3.37%。

## 已完成与缺项

已完成两组实际扩容、训练、固定面板冻结与独立评分。代码提交 `de675bbf98044a5715174ac3161228bf2ec10ffa` 已与远端核对。两侧均未运行完整七景，本版 RTL-4 Clean 与 WiSig 14-7 低城区也未测试。两份新增 IQ 配对数据均保留在 N607 独立 run 的 `new-source-pairs.pt` 中，独立评分与证据已读回。

- LoRa N210-2　[预登记](preregistration.md) · [启动核实](launch-poststate.json) · [合法源 U 会话容量](source-eligible-counts.json) · [扩容源配对实证](project:/local_artifacts/20261202-phase1-lora-expanded-joint-action-s2026121341-r01/readback/expanded-source.json) · [训练证明](project:/local_artifacts/20261202-phase1-lora-expanded-joint-action-s2026121341-r01/readback/fit.json) · [冻结权重](project:/local_artifacts/20261202-phase1-lora-expanded-joint-action-s2026121341-r01/readback/model.pt) · [冻结预测](project:/local_artifacts/20261202-phase1-lora-expanded-joint-action-s2026121341-r01/readback/screen.npz) · [独立评分及分组](artifact/readback/screen-score.json) · [原始时延](artifact/readback/source-b1.json)
- WiSig 14-7　[预登记](../20261202-phase1-wisig-expanded-joint-action-s2026121349-r01/preregistration.md) · [启动核实](../20261202-phase1-wisig-expanded-joint-action-s2026121349-r01/launch-poststate.json) · [合法源 U 会话容量](../20261202-phase1-wisig-expanded-joint-action-s2026121349-r01/source-eligible-counts.json) · [扩容源配对实证](project:/local_artifacts/20261202-phase1-wisig-expanded-joint-action-s2026121349-r01/readback/expanded-source.json) · [训练证明](project:/local_artifacts/20261202-phase1-wisig-expanded-joint-action-s2026121349-r01/readback/fit.json) · [冻结权重](project:/local_artifacts/20261202-phase1-wisig-expanded-joint-action-s2026121349-r01/readback/model.pt) · [冻结预测](project:/local_artifacts/20261202-phase1-wisig-expanded-joint-action-s2026121349-r01/readback/screen.npz) · [独立评分及分组](../20261202-phase1-wisig-expanded-joint-action-s2026121349-r01/artifact/readback/screen-score.json) · [原始时延](../20261202-phase1-wisig-expanded-joint-action-s2026121349-r01/artifact/readback/source-b1.json)
