# LoRa 论文接收机对抗网络加普通伪标签半监督

- run_id：`20261204-phase1-lora-authorra-pl-m3-r01`
- group_id：`phase1-lora-receiver-agnostic-author-pl`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：FAILED（远端真实源域 smoke 失败；无训练、目标预测或评分）

## 目的与对照

Shen 等作者 CIS、九层残差网络和 TX/RX 对抗训练，配对原监督版及普通 PL 版；与已完成 W24 clean 直接识别比较。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

- 论文作者网络在 PyTorch 中按公开结构移植；输入为作者信道无关谱图。Sup 行仅训练 TX/RX 监督和接收机梯度反转，PL 行在相同模型与预算上于第 97 至 112 轮加入源域普通伪标签，阈值 0.95、权重 1。两行分别记录所选检查点和完整训练的 PL 接受数。
- 两个 seed 2026092702 的 pilot 均按源 V 规则冻结，二者准确率均达到 20% 才在任何目标输入访问前固定扩展 seed 2026092701/03。未达到时只报告两条 pilot。
- 两方法均使用作者 0 至 49 dB AWGN；W24 的 95.22% 结果使用源端星地增强，跨方法解释保留该训练增强差异。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

- 本地真实源 L/U 数据完成检查点保存、重载与前向 smoke，未读取目标或 U 的 TX 标签；协议与训练/评分接口定向测试 9 项通过。
- 独立 P0/P1 审查发现最佳检查点的 PL 接受量统计需与全程统计分开；已修复，唯一一次定点复核通过。PL/Sup 训练、预测与评分产物按 variant/seed 隔离。
- N607 已完成普通账户预检；训练排队时逐次检查当前显存与进程数，保留其他 owner 工作。目标标签档案由本机独立评分器在对应行全部预测固定后读取。

## 结果与覆盖

N607 运行环境实际为 PyTorch 2.1.0 与 NumPy 2.2.5，`torch.from_numpy` 在 smoke 时因二者接口兼容问题抛出 `TypeError`。未产生性能结果；原 run、日志及状态保留。使用独立 r02 复现，修复数组交接，数据、模型和训练配方保持。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
