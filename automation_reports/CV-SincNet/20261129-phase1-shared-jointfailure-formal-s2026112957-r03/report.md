# 双专家困难包共同恢复正式测试 LoRa 技术补跑

- run_id：`20261129-phase1-shared-jointfailure-formal-s2026112957-r03`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

原正式矩阵 r01 的 LoRa 信道生成 spawn 子进程导入失败，已完成的 b200_2 clean 2000 包保留；原 WiSig PID 1005129/GPU 6 仍健康进行，不停止、不重训。线程补跑 r02 因在历史 W24 路径激活前提前导入相关模块，真实 checkpoint smoke 失败，未进入 LoRa 目标预测。r03 恢复 r01 的验证过的识别器导入顺序，并在源 U 执行真实权重及线程／串行信道逐值一致性检查后继续。模型、观测、物理样本、七景、五路和独立 truth-last 规则均按[原预登记](E:/codex/home/worktrees/wisig-r69-screen-audit/CVS-RFFI-repo/docs/goals/SHARED_JOINTFAILURE_FORMAL_20261129.md)固定。

原 WiSig worker 完全退出且冻结元数据核验后才复制其七景结果；LoRa 仅复用 r01 已完整完成的 b200_2 clean，其他单元独立补齐。两数据集完整预测均固定后才能独立连接正式真值。代码 `149a333352c24c3e47637b90ed4afa3c5e5dc2aa`；导入顺序及复用竞态经定向复核，完整真实权重 smoke 在本 run 首步执行。LoRa 使用 GPU 2 或 5，至少 8192 MiB 可用，不停止其他 owner。

LoRa r02 真实权重 smoke 导入顺序失败后的技术补跑；维持原 WiSig 健康 worker 与既有正式矩阵。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

归档传输 VERIFIED、远端编译 PASS；控制器 PID 1037929，LoRa worker 1037994/GPU 2，WiSig 继续复用 r01 PID 1005129/GPU 6。LoRa 真实 checkpoint smoke 与两条源 U 的线程／串行信道逐值一致性检查均通过，已复用 r01 b200_2 clean 2000 包；两侧正式预测进行中。此前 WiSig 开发预测涉及 13968 个不同物理 ID；另列的开发排除子集以这些 ID 和 LoRa b200_2 前 1200 位置为准。正式真值尚未连接。

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
