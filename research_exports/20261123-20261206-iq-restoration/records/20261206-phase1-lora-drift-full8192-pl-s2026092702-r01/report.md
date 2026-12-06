# LoRa drift 最佳源训练配方的 2×8192 输入

- run_id：`20261206-phase1-lora-drift-full8192-pl-s2026092702-r01`
- group_id：`phase1-lora-full8192-best-source-train`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（用户指定为 LoRa 正式对比版本）

## 目的与对照

用户指定：沿用该方法已有最高源训练准确率配方，改用完整 2×8192 IQ，从零训练单种子。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

冻结权重：源训练 2556/2800（91.29%），源验证 10427/12000（86.89%）；目标 clean 独立 truth-last 评分 25518/30000（85.06%），macro-F1 85.10%。最终阶段按源验证固定第 190 轮。

完整训练 PL 接受／曝光 39682/44800（88.58%）；所选 checkpoint 轨迹接受／曝光 14771/16800。U TX 真值与目标真值在训练时均未读取。

2026-12-06 用户在成绩公布后将本行指定为 DRIFT 的 LoRa 正式对比版本；定义见 `configs/drift_lora_current.json`。单种子，历史目标成绩已暴露。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 输入与复用的训练配方

本行输入为完整 2×8192 IQ，训练从零开始；沿用 20261206-phase1-lora-drift-rxce05-pl025-s2026092702-r16 的方法配方，该版本完整源训练准确率为 59.79%。源端星地增强、PL 与原模型机制保留，目标接收机及源/目标物理划分保持。

本机真实源数据和强制全接受 PL 的前向、反向及权重保存／加载 smoke 已通过，峰值显存 2219938816 字节；正式训练阈值仍使用原配方。GPU 策略：GPU5，空闲显存至少 4000 MiB，allocator 上限 .20；资源不足时后台等待。

按用户最高训练率选择 RX CE 权重 0.5、PL 权重 0.25；此前对应短输入接收机分支较弱，作为已知限制保留。

## 发布前验证

17 项定向检查通过；本机真实源数据的完整 8192 点、实际批次和全接受 PL smoke 已通过。独立 P0/P1 审查通过，训练配置保持 source-only，目标预测冻结后独立评分。

## N607 运行核验

发布 commit `10843fdff7de211828a35377618db080e5aa7abf`；发布压缩包传输 VERIFIED，远端编译 PASS。GPU 5，控制器 PID 3932259、训练 PID 3933058，远端 2×8192 真实源数据及全接受 PL smoke PASS，峰值显存 2191202304 字节。冻结后独立评分进程 PID 33632，无窗口后台运行。
