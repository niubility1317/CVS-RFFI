# 论文补充：主划分第三条独立 DURA 重训谱系

- run_id：`20261204-phase1-dura-f0-extra-s04-r01`
- group_id：`phase1-dura-f0-replica-variance`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：QUEUED，等待 GPU 6 空闲显存达到登记门槛。

## 目的与对照

增加独立 G 种子 2026092704，训练八阶段并配对三个冻结 PAMF 种子。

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

## 冻结矩阵

在已登记 G 种子 2026092702 和 2026092703 之外，新建独立的 2026092704 谱系。它从零按 coarse、action、R17、R38、R44、R46、R65、R69 八阶段训练，每阶段 E20／4940 更新，使用原 Main split 合法 L_s/U_s 源 IQ 与固定源模拟波形对，不读 TX 标签、F 或目标。新模型与原 DURA 使用同一数据契约，但原版历史 R69 与本次仓库重训实现分别披露。

完成冻结后，自动在 cross_rx 126000 条、cross_both 42000 条物理记录的 clean 和六 practical 视图生成恢复波形，连接三个固定 PAMF 模型种子，与原始及原 DURA 决策逐包配对。各 F/G 行的全部预测固定后独立 truth-last 评分；低分保留，不参与选模或重跑。

仅使用 N607 GPU 6，最多一条本 run worker；其他 owner 的 CUDA 进程计入每卡最多三个总进程，仅当 GPU 6 实际空闲显存至少 16000 MiB 时派发。首步真实源检查点无 query 冒烟，失败或源合同、数值及合法预测出现技术错误时停止新派发。其他 owner 的进程与输出保持。

## 队列读回

2026 年 12 月 4 日 23:30（香港时间）**VERIFIED／QUEUED**。实际执行提交 `ab0608aea0371c0eb39ec6f6b6a6c3fccf986aa1`，归档核对与远端编译通过，控制器 PID 1894325；已独立核对命令和工作目录。GPU 6 当时空闲 12785 MiB，低于登记门槛；控制器等待容量，之后自动进行源域冒烟和训练。[队列读回](n607_launch_readback.json)
