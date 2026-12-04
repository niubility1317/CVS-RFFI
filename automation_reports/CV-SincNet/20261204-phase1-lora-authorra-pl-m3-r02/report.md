# LoRa 论文接收机对抗网络加普通伪标签半监督

- run_id：`20261204-phase1-lora-authorra-pl-m3-r02`
- group_id：`phase1-lora-receiver-agnostic-author-pl`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：REPLACED；源域 smoke 通过，等待阶段按用户要求结束，未开始训练或预测。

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

- r01 在 N607 源域 smoke 因 PyTorch 2.1 和 NumPy 2.2 直接转换报错而停止，未开始训练或访问目标。r02 将数组交接改为缓冲区转换；远端真实源样本路径已验证，相关定向测试通过。
- 独立审查及针对 checkpoint PL 接受量、环境兼容性两次各自问题的定点复核通过；PL/Sup 训练、预测与评分产物按 variant/seed 隔离。
- N607 使用普通账户；训练排队时逐次检查当前显存与进程数，保留其他 owner 工作。目标标签档案由本机独立评分器在对应行全部预测固定后读取。
- 2026-12-04 17:34（香港时间）远端控制器 PID 1219901，CWD 为 r02 release；smoke 完成并已观察到等待日志增长。本机独立评分进程已启动。读回：`E:/type10-7/local_artifacts/lora_author_ra_pl_20261204/post_launch_readback.json`。
- 用户要求直接在 N607 启动后，已核对并停止本 run 的等待控制器及本机评分等待进程；其余 owner 未触碰。按相同方法和矩阵以 r03 启动。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
