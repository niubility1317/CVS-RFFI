# 独立逐包归一化恢复：同包教师小幅修正

- run_id：`20261208-phase1-independent-relative-map-teacher-repair-lora-wisig-s2026120801-r01`
- group_id：`phase1-independent-relative-map-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

两侧使用同一恢复器和同一训练规则，只继承各自本域特征版的锚点与接收作用。对冻结锚点的错包，从本域源 L/U 的同包 Clean 教师分布生成限幅修正，教师判决核实后作时域与实谱训练目标。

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

## 实际启动

**VERIFIED。** N607 上 LoRa 使用 GPU 3，WiSig 使用 GPU 7。发布包校验和远端编译均通过。控制器及两侧 worker 的实际工作目录、启动参数和物理 GPU 与预登记一致。

两个 worker 均按实际 L/U 行、模拟 ID 和场景匹配本域父版，只载入锚点和接收作用。两侧通过原生 IQ、同域冻结教师分类及表征梯度和源仿真闭合检查。目前正在生成源观测和修正目标，七景预测尚未开始。

两侧各新增 1,600 步时域先验和 1,600 步实谱增益训练。逐包搜索仅在本域源 L/U 上运行。目标选取只使用同包 Clean 的冻结分类分布，预测仍沿用原生 IQ 单一路径。运行证据保存在本机归档的 `launch-verification.json`。

### 同包修正目标接纳与实际训练

两侧均已完成目标搜索并进入实际优化。每侧使用 6,080 个本域源 L/U 物理包，每包有两组观测。下表中的比例以全部 12,160 个观测包次为分母。

| 数据集 | 第一组接纳 | 第二组接纳 | 接纳总数 | 占观测包次 | 搜索用时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa | 1,171 | 1,997 | 3,168 | 26.05% | 1175.09 s |
| WiSig | 837 | 1,275 | 2,112 | 17.37% | 612.62 s |

搜索用时为常规参考和接纳计数两个工件的落盘时间差。这些计数表示训练参考的实际替换量，识别指标由冻结后对源 V 的独立评分给出。相关计数和首批实际更新的读回归档为 `source-teacher-targets-start.json`。
