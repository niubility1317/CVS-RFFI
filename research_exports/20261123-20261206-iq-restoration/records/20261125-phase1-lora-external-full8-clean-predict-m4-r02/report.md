# LoRa 四外部全前导已经冻结权重的 clean 预测接续

- run_id：`20261125-phase1-lora-external-full8-clean-predict-m4-r02`
- group_id：`phase1-pamf-lora-transfer`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

原 run 的训练和源冻结全部复用。Python 3.8 预处理导入修复后，逐行以原方法及确切原 stage 权重做一次源无目标前向并开始盲 clean 预测。新目录仅承接预定测试。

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

## 已核实接续

N607 预测接续 release、原训练代码及数据契约 VERIFIED。IB-RFF 已在原冻结权重上通过真实 L 无目标检查并写入实际 clean 预测分片。剩余行沿用 r01 正常原训练，接续仅等待各冻结记录。独立 scorer 运行，等四行 15 个接收机的完整分片。

### 三个已冻结模型的读回

当前已生成 RIEI、DRIFT-v2、IB-RFF 各 15 个 clean 预测分片。RIEI 冻结 E93，L 2800/2800、V 10796/12000；DRIFT-v2 冻结 E186，L 2800/2800、V 7377/12000；IB-RFF 冻结 stage 2 E73，L 2611/2800、V 10310/12000。SDG-SEI 仍沿原登记训练，评分进程等待同一四行矩阵齐全。

## 同模型 clean 测试（VERIFIED）

10 类（TX31–40）、5 台源接收机，物理划分 `lora_rx5_main_v1:392005`，单种子 2026092702。每个模型 `L_s=2800`、`V=12000`，训练不使用星地增强。逐方法保留原生训练损失。输入每包 8 个 chirp，每 chirp 384 个复数点，首尾特征分别减去中间 6 个 chirp 的特征均值。每个冻结识别器在同样 15 台目标接收机、30000 包 clean 上预测。四项预测共 60 个分片冻结后，独立程序才读取真值。

| 方法 | 冻结轮 | 源训练 L | 源验证 V | Clean | Macro-F1 | 历史同种子增益（百分点） |
|---|---:|---:|---:|---:|---:|---:|
| RIEI | E93 | 100.00% | 89.97% | 84.67%（25402/30000） | 84.78% | +38.60 |
| DRIFT-v2 | E186 | 100.00% | 61.48% | 64.56%（19368/30000） | 64.33% | +22.42 |
| IB-RFF | 阶段 2 E73 | 93.25% | 85.92% | 77.78%（23335/30000） | 77.67% | +29.58 |
| SDG-SEI | E363 | 96.71% | 91.29% | 90.37%（27110/30000） | 90.38% | +39.95 |

历史比较为原始 r02 同物理协议与同模型种子的 raw clean 结果。新版本同时涉及输入、首尾读出和训练预算，表中差值是整版收益。

原训练发布保留了四个有效源冻结权重。旧预测调度器因 Python 3.8 导入兼容问题退出，通过此不可覆盖接续 run 从四个原冻结权重完成盲测，未重训。

逐接收机、发射机和同模型计数见 project:/local_artifacts/20261125-phase1-lora-external-full8-clean-predict-m4-r02/same_row_source_and_clean.json。
