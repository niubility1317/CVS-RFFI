# LoRa PAMF-Tri clean 分支和损失快速筛选

- run_id：`20261125-phase1-lora-pamf-tri-clean-branch-loss-m7-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

沿用同合同同种子 E140，完整源 V 12,000；N607 七行各 8 轮 704 步，U 每步 16。比较频域与 PA 池化、频谱网格、参考分支宽度、跨 RX 对比和 KL 权重。复用已有 256 点 clean 缓存，只在源域筛选。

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

## 已核实状态

N607 可用进程、工作目录和源训练日志已读回。快速分支筛选只读 256 点 clean 源缓存，目标路径未传入。

## 运行读回

7 行均完成，只有源域诊断。第 8 轮全量验证为 72.70%–73.13%，各行最佳都留在初始化 E0，在此预算下没有发现频率、PA、参考宽度、重配损失的收益。
