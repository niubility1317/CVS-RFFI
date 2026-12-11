# LoRa STAR B 8192 点、200 轮 池化 128 版

- run_id：`20261212-phase1-lora-star8192-pool128-e200-wd-pl095-s2026092702-r01`
- group_id：`phase1-lora-star8192-e200-capacity-ablation`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

同种子 200 轮容量对照：保持 STAR B 机制、源星地增强与 PL 0.95；末层特征自适应均值池化至 128 位点。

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

## 问题诊断与 200 轮方案（2026-12-12）

完整读取 2×8192、PL 0.95 及相关对照的全部 100 轮 epochs.jsonl 和训练 stdout。旧版冻结模型源 L 100.00%、源 V 75.18%，后期源验证 NLL 升高；其 PL 激活后的接受量为 21405/336000，约 6.37%。教师冻结于 E40，源 V 温度校准值为 1.937。现象支持过拟合与教师置信度不足的排查，但现有日志无法单独证明原因。

全长 8192 输入经 STAR IQ/FFT 编码及卷积后，原第一全连接层为 512×32384，共 16580608 个权重；W24 版本该层为 512×13440。输入表示、维度和容量同时变化，二者目标分数差异尚需控制实验分解。

固定两组匹配单种子：源域同一划分和缓存；STAR B 复数卷积、域分离、双 BN、随机分类器、双置信度 PL 0.95 及源端星地增强保持；两组从零训练 200 轮，L/U 批量 16/32，教师 E80 冻结，CE ramp E80–E110，Adam 模型权重衰减 1e-4，学习率日程至 E200，E151–E200 推理参数平均。完整输入和 STAR 2×65536 IQ/FFT 编码保持。

本行在最终卷积特征展平前使用无参数自适应平均池化至 128 位置；第一全连接层输入 16384，权重 8388608。

两行属于预先固定的对照矩阵，各自冻结后依次自动预测 15 个目标接收机的 clean 包，全部预测完成后独立 truth-last 评分；测试结果不用于调整另一行或选模。该目标基准已在历史实验中暴露。先在源域和实际 8192 点 L16/U32 上完成 smoke，再自动进入训练。独立 P0/P1 审查未发现阻断项。

完整历史日志副本：E:/type10-7/local_artifacts/lora_star_full8192_20261212_analysis/previous_runs_logs.json。旧 2×8192 评分：E:/type10-7/local_artifacts/20261206-phase1-lora-star-b-full8192-pl095-s2026092702-r03/readout/scores-star_b-2026092702.json。

## N607 启动核验（2026-12-12）

VERIFIED：GPU 4 真实源 L16/U32 smoke PASS，接受分支 32/32，peak allocated 4,977,895,424 字节；训练 PID 279676。已读回 2×8192、200 epoch、teacher E80、PL 0.95、pool128 的实际配置。独立评分进程在本机后台等待冻结预测。
