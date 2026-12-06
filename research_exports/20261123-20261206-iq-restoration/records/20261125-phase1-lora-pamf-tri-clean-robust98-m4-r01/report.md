# LoRa PAMF-Tri 全前导 98% 源域晋级实验

- run_id：`20261125-phase1-lora-pamf-tri-clean-robust98-m4-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

四行均为 384 点×8 chirp、原首尾差分、随机初始化、64 轮有标签监督后接 16 轮完整 REPL。保留匹配对照，正交控制频谱首尾差分和 0.12 有标签联合特征跨源 RX 对比。训练星地增强为零。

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

N607 归档传输、编译、真实源 smoke VERIFIED。通过命令行、CWD 和增长日志读回四行物理 GPU3/6/5/7。本机独立提交包通过 smoke，RTX 5070 Ti 组合候选已进入训练。独立评分器等待源验证晋级。

## 已核实结果

4 行从零训练均完成，源最高为联合特征跨 RX 约束，11536/12000（96.133%），同预算对照11486/12000。频谱和组合分别11475、11504。没有候选过98%源门槛，收尾状态 SOURCE_DIAGNOSTIC_COMPLETE，未发起 clean 目标预测。
