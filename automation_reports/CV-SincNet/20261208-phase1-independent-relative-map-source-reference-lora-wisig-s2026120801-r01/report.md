# 独立逐包归一化恢复：最小改动源参考

- run_id：`20261208-phase1-independent-relative-map-source-reference-lora-wisig-s2026120801-r01`
- group_id：`phase1-independent-relative-map-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：RUNNING（已核实双侧实际启动）

## 目的与对照

两侧各用本域源 L/U，从零训练同一恢复器。以本域冻结教师筛选最小改动源参考，分训锚点、时域修正和实增益。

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

## 同一训练参考规则

两侧使用同一 1,069,969 参数恢复器，并从零拟合固定的 3,200 步锚点、1,600 步时域修正和 1,600 步实增益。各自只用本域 960 个源 L 和 5,120 个源 U。物理采样和两条受扰视图沿用原生 Clean 锚点版的抽样，不继承其恢复权重。LoRa W24 E104 和 WiSig Tri-SIG-TIME SSL F0 各自冻结，并按各自既有本域数据合同使用。源 U 真实 TX 不可用，源 V 与目标均不进入拟合。

对同一条受扰训练波形，在真实模拟去噪接收信号、按整数时延及常相位匹配的本域 Clean、只匹配常相位的 Clean、原生 Clean 中选择参考。对齐时在 ±48 点内计算零边界复相关。参考经正实 RMS 匹配后，用同包冻结教师的 Clean 类别和余量筛选，余量上限为 0.5。选择满足余量且相对实收的 RMS 改动最小的参考。若原生 Clean 缩放后不再满足余量，保留同包原 Clean 作为可行参考。训练参考离线生成，无推理依赖。

锚点估计器学习从选中参考到无新增噪声接收信号的作用，方差用同次源模拟的真实添加噪声拟合。保持原逐包作用能量、两段各两步 CG、45% 累计编辑上限和原生 IQ 输入输出。时域修正使用同一参考的限幅差量，实增益阶段沿用冻结教师的差量保护训练。

## 留出源 U 的参考可达性

沿用各侧 60 个未参加拟合的源 U，离线用同包 Clean 判决检验参考集合。表中仅统计最后选择无新增噪声接收信号的包数。

| 场景 | LoRa | WiSig |
| --- | ---: | ---: |
| 高郊区 | 57 | 60 |
| 高城区 | 56 | 57 |
| 中城区 | 54 | 49 |
| 低城区 | 45 | 40 |

在低城区，旧原生 Clean 参考相对实收的改动中位数为 LoRa 140.76% 和 WiSig 141.59% RMS。参考选择后的中位数为 54.99% 和 52.37%。这些参考使用源仿真真分量和同条源 Clean，仅用于训练可达性。训练权重冻结后的源 V 七景识别准确率独立报告。完整数据见 `local_artifacts/20261208-phase1-independent-relative-map-source-reference-lora-wisig-s2026120801-r01/heldout-source-reference.json`，原生 Clean 失败对照见[前版源评分](../20261208-phase1-independent-relative-map-canonical-anchor-lora-wisig-s2026120801-r01/report.md)。

## 定向验证

本地验证覆盖 8,192 点和 256 点 FFT 对齐、教师筛选等价、双视图参考写回及锚点、时域先验、实增益的阶段梯度。独立 P0/P1 复核通过。源域开发候选的正式目标入口拒绝该 run。

## 启动核实

**VERIFIED。** N607 发布包一致，远端编译通过。已核对控制器及双侧实际训练进程的命令、工作目录、分配 GPU 和日志增长。LoRa GPU3、WiSig GPU7 均通过真实源 IQ 的无目标 smoke、同域冻结教师梯度及原模拟信号回放。两侧正在准备此前登记的本域源参考，中途状态不作为七景结果。启动证据见 `local_artifacts/20261208-phase1-independent-relative-map-source-reference-lora-wisig-s2026120801-r01/launch-verification.json`。

## 双侧实际训练参考

N607 的实际抽样均与各自前版的源行、仿真 ID 和两条视图逐项匹配。每侧各用 960 个 L 和 5,120 个 U，共 12,160 条训练观测。两份实际参考选择记录均已独立读回。

| 数据集 | 模拟去噪接收 | 对齐时延与相位的 Clean | 只对齐相位的 Clean | 原生 Clean |
| --- | ---: | ---: | ---: | ---: |
| LoRa | 11,323 | 404 | 390 | 43 |
| WiSig | 9,783 | 708 | 747 | 922 |

去噪接收的占比分别为 LoRa 93.12%、WiSig 80.45%。按视图计数见 `local_artifacts/20261208-phase1-independent-relative-map-source-reference-lora-wisig-s2026120801-r01/reference-counts-readback.json`。上述分布属于训练参考，源 V 判决由冻结权重另行验证。

## 估计算子的直接残差校正

使用更改训练参考前的两套冻结权重，在相同的两侧各 60 个留出源 U 上测试。固定每包的估计作用 \(A\)、旧锚点 \(x_0\) 和逐包作用能量 \(g\)，保留 \(I+A^*A/g\) 与两次 CG。用 \(A^*(u-Ax_0)/g\) 代替网络提案。令 \(u\) 分别为实收观测和同包仿真去噪观测。另一对照将提案乘 \(g/(g+v)\)，其中 \(v\) 为同模型估计的归一化噪声方差。CG 左侧保持同一作用能量。报告的判决统一按旧锚点 RMS 输入读出。

| 原生 Clean 锚点版，低城区 | 锚点 | 完整网络 | 带噪数据校正并限幅 | 带噪降权并限幅 | 去噪数据校正并限幅 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa | 16 | 12 | 16 | 16 | 17 |
| WiSig | 43 | 41 | 44 | 44 | 49 |

每格为 60 包中与同包 Clean 教师判决一致的包数。LoRa 低城区旧锚点 RMS 中位数是实收的 10.98%，17 包低于实收的 10%。其估计接收 \(A(x_0)\) 的 RMS 中位数为实收的 1.15%。以实收 RMS 为分母，未限幅带噪修正的中位数从 192.29% 经降权降至 6.76%，但限幅后的判决一致数仍为 16。WiSig 低城区旧锚点 RMS 中位数是实收的 95.23%。带噪与模拟去噪输入的差距提示后者仍有可恢复信息。单独给旧估计算子增加直接残差回写，缺少双侧共同的判决收益。

本对照包含原指纹微调与原生 Clean 锚点版，当前训练进程未修改。源 TX、源 V 和目标读取均为零。详细配对计数、作用尺度和方差缩放量见本轮 `learned-operator-data-controls.json`、`learned-operator-scale-controls.json`、`variance-weighted-data-controls.json`。
