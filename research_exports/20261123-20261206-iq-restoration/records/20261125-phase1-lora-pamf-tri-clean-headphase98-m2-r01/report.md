# LoRa PAMF-Tri 首部特征与包内相位曲率 98% 晋级

- run_id：`20261125-phase1-lora-pamf-tri-clean-headphase98-m2-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

同一 384 点×8 chirp，64 轮源监督加 16 轮原 REPL。两行屏蔽首尾适配器的尾差分输入，尾 chirp 仍进入其余分支；候选另外用 12 维相干包内二阶相位。全部从零，训练不加入星地增强。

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

## 运行证据

N607 Git OID、归档传输、远端编译和真实源 smoke 均 VERIFIED。两条训练在物理 GPU3/7，已核对 PID/CWD、命令和持续日志。训练从零、禁用星地增强。独立 clean scorer 等待 98% 源验证门槛。

## 完整同口径源域结果

N607 两行各完成80轮。首部对照11648/12000（97.067%），首部与包内相位11685/12000（97.375%），均只有源域结果。源冠军冻结 E76，L=2785/2800。本机同配方也在E76冻结为11685/12000，L=2787/2800。达到源域晋级前独立评分器按预登记结束。

同源筛选中，早先联合跨 RX 和此相位源模型的固定 0.25/0.75 logits 混合为11690/12000，只比单相位模型多5包。继续追踪单模型结果。
