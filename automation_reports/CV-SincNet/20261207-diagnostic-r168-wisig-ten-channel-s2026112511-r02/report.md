# R168 固定物理反演在 WiSig 十类模拟信道上的配对诊断

- run_id：`20261207-diagnostic-r168-wisig-ten-channel-s2026112511-r02`
- group_id：`r168-wisig-simulator-channel-transfer`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED

## 目的与对照

沿用历史 60 个 WiSig 源 V 包及 70 个条件的同一次生成结果，比较直通、逐点精确减扰、原版 R168 独立物理反演的识别准确率。不训练。

## 数据、seed与模型来源

60 个包的物理 ID 顺序由原面板抽样代码恢复，并通过归档 Clean IQ 逐值对齐核实。源 V 真值由原 WiSig 评分入口按物理 ID 匹配。数据角色、种子、模型来源和逐行配置见登记。

## 执行与存储

N607 控制器 PID 1575040，预测进程 PID 1575067，物理 GPU 6。真实冻结识别器无查询检查、发布传输核对及远端编译均通过。预测日志在同一进程连续增长，退出后由独立 CPU 子进程评分。

## 结果与覆盖

VERIFIED。N607 全部 70 个干扰条件与 Clean 均已完成，预测进程使用 GPU 6，独立 CPU 评分在 71 个条件的预测全部固定后读取源 V 标签。正式目标端读取为零。
沿用历史 60 个 WiSig Main 源 V 物理包，5 个接收机、3 天，每个 RX/day 组合 4 包。所有条件共享这 60 个物理包，共 4,200 个受扰包次。增强 Full Low Urban 再双倍包含在 26 个双倍功率条件中。识别器及原默认头与 R168 相同。

精确减扰逐点使用归档受扰和无噪观测间的差。R168 独立物理解在此基础上使用该包的实际接收算子及匹配伴随，将剩余名义噪声设为零，以固定 0.05 正则和 12 步共轭梯度反演。

Clean 三臂分别判对 59／59／59 包，共 60 包。70 个干扰条件中，R168 相对直通有 64 个提高、6 个持平、0 个下降。 六个持平项均为 Practical High。相对仅精确减扰，R168 在 70 个条件全部多判对。按所有受扰包次加权，直通、精确减扰和 R168 的识别准确率分别为 66.02%、69.62% 和 96.71%。

### 十类汇总

行内准确率按该类全部条件和包计算。增益与 95% 区间的单位为百分点。重采样在接收机与日期组合内按物理包进行，同包不同信道视图共享重采样索引。

| 信道族 | 原始条件数 | 原始直通 | 原始精确减扰 | 原始 R168 | 原始增益及区间 | 双倍条件数 | 双倍直通 | 双倍精确减扰 | 双倍 R168 | 双倍增益及区间 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Practical | 24 | 80.76% | 84.65% | 96.53% | +15.76 [+12.85, +18.75] | 13 | 78.97% | 83.33% | 96.54% | +17.56 [+14.10, +20.90] |
| 弱 LEO | 3 | 72.22% | 75.00% | 98.89% | +26.67 [+19.44, +33.89] | 3 | 69.44% | 72.22% | 98.89% | +29.44 [+22.78, +36.11] |
| 旧版物理卫星 | 3 | 66.11% | 68.33% | 97.78% | +31.67 [+25.56, +37.78] | 3 | 58.33% | 59.44% | 97.22% | +38.89 [+32.22, +45.56] |
| 稀疏多径与多普勒 | 2 | 48.33% | 50.00% | 99.17% | +50.83 [+44.17, +57.50] | 1 | 40.00% | 50.00% | 98.33% | +58.33 [+46.67, +70.00] |
| I/Q 镜像与有色噪声 | 2 | 44.17% | 44.17% | 95.00% | +50.83 [+43.33, +58.33] | 1 | 33.33% | 41.67% | 93.33% | +60.00 [+48.33, +71.67] |
| 多径与脉冲噪声 | 2 | 46.67% | 53.33% | 96.67% | +50.00 [+41.67, +58.33] | 1 | 40.00% | 50.00% | 98.33% | +58.33 [+46.67, +70.00] |
| 三径分数时延与采样钟偏 | 2 | 43.33% | 49.17% | 95.83% | +52.50 [+43.33, +60.83] | 1 | 40.00% | 46.67% | 95.00% | +55.00 [+45.00, +65.00] |
| 加速多普勒 | 2 | 49.17% | 51.67% | 96.67% | +47.50 [+38.33, +56.67] | 1 | 48.33% | 50.00% | 98.33% | +50.00 [+40.00, +61.67] |
| 时变多径 | 2 | 30.83% | 30.00% | 94.17% | +63.33 [+55.00, +70.83] | 1 | 30.00% | 30.00% | 93.33% | +63.33 [+51.67, +75.00] |
| 窄带干扰 | 2 | 36.67% | 37.50% | 96.67% | +60.00 [+51.67, +68.33] | 1 | 28.33% | 33.33% | 95.00% | +66.67 [+56.67, +76.67] |
| 全条件加权 | 44 | 67.08% | 70.30% | 96.70% | +29.62 [+26.82, +32.50] | 26 | 64.23% | 68.46% | 96.73% | +32.50 [+29.55, +35.51] |

### 各条件逐包结果

各条件分母均为 60。改对／误改以直通为参照。R168 比减扰的变化可用于判断已知接收算子反演的额外作用。归档条件名称可直接对应[逐条件评分](<E:/type10-7/local_artifacts/20261207-diagnostic-r168-wisig-ten-channel-s2026112511-r02/scores.json>)。

| 条件 | 直通正确 | 精确减扰正确 | R168 正确 | 改对／误改 | R168 比直通及区间（百分点） | R168 比减扰（百分点） |
|---|---:|---:|---:|---:|---:|---:|
| clean | 59 | 59 | 59 | 0／0 | +0.00 [+0.00, +0.00] | +0.00 |
| practical/default/full/practical_high | 59 | 58 | 59 | 0／0 | +0.00 [+0.00, +0.00] | +1.67 |
| practical/default/full/practical_mid | 52 | 55 | 58 | 6／0 | +10.00 [+3.33, +16.67] | +5.00 |
| practical/default/full/practical_low_suburban | 55 | 57 | 59 | 4／0 | +6.67 [+3.33, +10.00] | +3.33 |
| practical/default/full/practical_high_urban | 53 | 53 | 58 | 5／0 | +8.33 [+3.33, +15.00] | +8.33 |
| practical/default/full/practical_mid_urban | 40 | 45 | 57 | 18／1 | +28.33 [+18.33, +38.33] | +20.00 |
| practical/default/full/practical_low_urban | 36 | 38 | 56 | 21／1 | +33.33 [+23.33, +45.00] | +30.00 |
| practical/default/residual/practical_high | 59 | 58 | 59 | 0／0 | +0.00 [+0.00, +0.00] | +1.67 |
| practical/default/residual/practical_mid | 52 | 55 | 58 | 6／0 | +10.00 [+3.33, +16.67] | +5.00 |
| practical/default/residual/practical_low_suburban | 55 | 57 | 59 | 4／0 | +6.67 [+3.33, +10.00] | +3.33 |
| practical/default/residual/practical_high_urban | 53 | 53 | 58 | 5／0 | +8.33 [+3.33, +15.00] | +8.33 |
| practical/default/residual/practical_mid_urban | 42 | 47 | 57 | 16／1 | +25.00 [+15.00, +35.00] | +16.67 |
| practical/default/residual/practical_low_urban | 37 | 39 | 56 | 20／1 | +31.67 [+20.00, +43.33] | +28.33 |
| practical/strong/full/practical_high | 59 | 58 | 59 | 0／0 | +0.00 [+0.00, +0.00] | +1.67 |
| practical/strong/full/practical_mid | 50 | 55 | 58 | 8／0 | +13.33 [+6.67, +21.67] | +5.00 |
| practical/strong/full/practical_low_suburban | 55 | 57 | 59 | 4／0 | +6.67 [+1.67, +11.67] | +3.33 |
| practical/strong/full/practical_high_urban | 53 | 52 | 59 | 6／0 | +10.00 [+3.33, +16.67] | +11.67 |
| practical/strong/full/practical_mid_urban | 41 | 45 | 56 | 16／1 | +25.00 [+15.00, +35.00] | +18.33 |
| practical/strong/full/practical_low_urban | 27 | 35 | 57 | 30／0 | +50.00 [+39.96, +61.67] | +36.67 |
| practical/strong/residual/practical_high | 59 | 58 | 59 | 0／0 | +0.00 [+0.00, +0.00] | +1.67 |
| practical/strong/residual/practical_mid | 50 | 55 | 58 | 8／0 | +13.33 [+6.67, +21.67] | +5.00 |
| practical/strong/residual/practical_low_suburban | 55 | 57 | 59 | 4／0 | +6.67 [+1.67, +11.67] | +3.33 |
| practical/strong/residual/practical_high_urban | 53 | 52 | 59 | 6／0 | +10.00 [+3.33, +16.67] | +11.67 |
| practical/strong/residual/practical_mid_urban | 41 | 45 | 56 | 16／1 | +25.00 [+15.00, +35.00] | +18.33 |
| practical/strong/residual/practical_low_urban | 27 | 35 | 57 | 30／0 | +50.00 [+39.96, +61.67] | +36.67 |
| weak_leo/leo_clear_weak | 44 | 46 | 59 | 16／1 | +25.00 [+15.00, +35.00] | +21.67 |
| weak_leo/leo_low_elev_weak | 41 | 43 | 59 | 19／1 | +30.00 [+18.33, +41.67] | +26.67 |
| weak_leo/leo_rain_weak | 45 | 46 | 60 | 15／0 | +25.00 [+15.00, +35.00] | +23.33 |
| legacy_sat/clear_leo | 48 | 47 | 59 | 11／0 | +18.33 [+10.00, +28.33] | +20.00 |
| legacy_sat/rain_leo | 41 | 46 | 59 | 19／1 | +30.00 [+20.00, +41.67] | +21.67 |
| legacy_sat/storm_mp | 30 | 30 | 58 | 28／0 | +46.67 [+35.00, +56.67] | +46.67 |
| sparse_doppler/sparse_nominal | 26 | 30 | 60 | 34／0 | +56.67 [+46.67, +66.67] | +50.00 |
| sparse_doppler/sparse_wide | 32 | 30 | 59 | 27／0 | +45.00 [+35.00, +55.00] | +48.33 |
| image_ar/colored_nominal | 24 | 25 | 57 | 33／0 | +55.00 [+43.33, +66.67] | +53.33 |
| image_ar/colored_reverse | 29 | 28 | 57 | 29／1 | +46.67 [+35.00, +58.33] | +48.33 |
| multipath_burst/impulse_nominal | 24 | 30 | 59 | 35／0 | +58.33 [+46.67, +70.00] | +48.33 |
| multipath_burst/impulse_heavy | 32 | 34 | 57 | 25／0 | +41.67 [+31.67, +53.33] | +38.33 |
| fractional_clock/nominal | 25 | 29 | 59 | 34／0 | +56.67 [+46.67, +66.67] | +50.00 |
| fractional_clock/stress | 27 | 30 | 56 | 31／2 | +48.33 [+35.00, +60.00] | +43.33 |
| accelerating_doppler/nominal | 30 | 29 | 59 | 29／0 | +48.33 [+36.67, +60.00] | +50.00 |
| accelerating_doppler/stress | 29 | 33 | 57 | 30／2 | +46.67 [+33.33, +60.00] | +40.00 |
| time_selective/nominal | 18 | 18 | 56 | 38／0 | +63.33 [+51.67, +75.00] | +63.33 |
| time_selective/stress | 19 | 18 | 57 | 39／1 | +63.33 [+53.33, +73.33] | +65.00 |
| narrowband/nominal | 20 | 20 | 57 | 38／1 | +61.67 [+50.00, +73.33] | +61.67 |
| narrowband/stress | 24 | 25 | 59 | 35／0 | +58.33 [+48.33, +68.33] | +56.67 |
| practical/default/full/practical_high/double_power | 59 | 58 | 59 | 0／0 | +0.00 [+0.00, +0.00] | +1.67 |
| practical/default/full/practical_mid/double_power | 51 | 55 | 58 | 7／0 | +11.67 [+5.00, +18.33] | +5.00 |
| practical/default/full/practical_low_suburban/double_power | 54 | 57 | 59 | 5／0 | +8.33 [+3.33, +13.33] | +3.33 |
| practical/default/full/practical_high_urban/double_power | 53 | 53 | 58 | 5／0 | +8.33 [+3.33, +15.00] | +8.33 |
| practical/default/full/practical_mid_urban/double_power | 45 | 46 | 57 | 13／1 | +20.00 [+10.00, +30.00] | +18.33 |
| practical/default/full/practical_low_urban/double_power | 32 | 37 | 57 | 25／0 | +41.67 [+31.67, +53.33] | +33.33 |
| practical/default/residual/practical_high/double_power | 59 | 58 | 59 | 0／0 | +0.00 [+0.00, +0.00] | +1.67 |
| practical/default/residual/practical_mid/double_power | 51 | 55 | 58 | 7／0 | +11.67 [+5.00, +18.33] | +5.00 |
| practical/default/residual/practical_low_suburban/double_power | 54 | 57 | 59 | 5／0 | +8.33 [+3.33, +13.33] | +3.33 |
| practical/default/residual/practical_high_urban/double_power | 53 | 53 | 58 | 5／0 | +8.33 [+3.33, +15.00] | +8.33 |
| practical/default/residual/practical_mid_urban/double_power | 45 | 48 | 57 | 13／1 | +20.00 [+10.00, +30.00] | +15.00 |
| practical/default/residual/practical_low_urban/double_power | 32 | 38 | 57 | 25／0 | +41.67 [+31.67, +53.33] | +31.67 |
| weak_leo/leo_clear_weak/double_power | 43 | 44 | 59 | 17／1 | +26.67 [+16.67, +38.33] | +25.00 |
| weak_leo/leo_low_elev_weak/double_power | 38 | 42 | 59 | 21／0 | +35.00 [+25.00, +45.00] | +28.33 |
| weak_leo/leo_rain_weak/double_power | 44 | 44 | 60 | 16／0 | +26.67 [+18.33, +36.67] | +26.67 |
| legacy_sat/clear_leo/double_power | 42 | 42 | 59 | 18／1 | +28.33 [+18.33, +40.00] | +28.33 |
| legacy_sat/rain_leo/double_power | 34 | 38 | 59 | 26／1 | +41.67 [+31.67, +51.67] | +35.00 |
| legacy_sat/storm_mp/double_power | 29 | 27 | 57 | 28／0 | +46.67 [+36.67, +56.67] | +50.00 |
| sparse_doppler/sparse_nominal/double_power | 24 | 30 | 59 | 35／0 | +58.33 [+46.67, +70.00] | +48.33 |
| image_ar/colored_nominal/double_power | 20 | 25 | 56 | 36／0 | +60.00 [+48.33, +71.67] | +51.67 |
| multipath_burst/impulse_nominal/double_power | 24 | 30 | 59 | 35／0 | +58.33 [+46.67, +70.00] | +48.33 |
| fractional_clock/nominal/double_power | 24 | 28 | 57 | 33／0 | +55.00 [+45.00, +65.00] | +48.33 |
| accelerating_doppler/nominal/double_power | 29 | 30 | 59 | 30／0 | +50.00 [+40.00, +61.67] | +48.33 |
| time_selective/nominal/double_power | 18 | 18 | 56 | 38／0 | +63.33 [+51.67, +75.00] | +63.33 |
| narrowband/nominal/double_power | 17 | 20 | 57 | 40／0 | +66.67 [+56.67, +76.67] | +61.67 |
| practical/strong/full/practical_low_urban/double_power | 28 | 35 | 57 | 29／0 | +48.33 [+36.67, +58.33] | +36.67 |

## 可复核证据

首次发布的 Practical 模块导入顺序发生冲突，在源 V 矩阵预测前停止。替代 run 在识别器引导前加载原归档仿真模块，完整复跑同一科学矩阵，执行提交为 `5afecdd4681626a04d8bfe6ba9dcce89e8b659a3`。
同次归档受扰与无噪观测最大相对复现误差为 0.00e+00。算子前向最大相对误差为 2.33e-07，实线性伴随检查最大相对误差为 2.84e-08。
识别结果限定在模拟器逐包提供实际扰动和接收算子的 WiSig 源域诊断。置信区间反映本次 60 个包按 RX/day 分层重采样的波动。

机器可读评分、分组结果、波形 NMSE 和预测复现误差见本地原始证据。
