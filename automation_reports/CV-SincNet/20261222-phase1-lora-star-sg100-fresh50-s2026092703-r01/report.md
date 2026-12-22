# LoRa STAR E 在线增强 50% 论文补种子 2026092703

- run_id：`20261222-phase1-lora-star-sg100-fresh50-s2026092703-r01`
- group_id：`phase1-lora-star-e-paper-20261222`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

在 C 版基础上，星地分支按 50% 概率从同一源 IQ 重新生成带噪声、相关相位误差和残余频偏的训练样本。其余使用既有全信道增强缓存。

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

## QUEUED

N607 VERIFIED. Git 1cff92de9, transfer verified, compile PASS. Checked dispatch PID 1259299, release cwd, argv and state.json WAITING_GPU before source smoke. Independent truth-last controller PID 36596. One 100-epoch fit, 15 receivers x 7 views. No change to the reference seed.

## QUEUED

2026-12-22 用户指定按实际剩余显存调度。原控制器 1259299 只处于 WAITING_GPU/smoke，核实目录仅有 state.json 且没有子进程后退出。新控制器 1265255，代码 831c44229，位于 20261222-phase1-pagr-paper-wisig-lora-m6-r01-release。0–7 卡按实际可用显存至少 6500 MiB 排队，每卡至多一个本任务进程。沿用原发布代码、run ID、训练参数、预测与本地独立评分器。

## FAILED

技术失败。真实源端 smoke 通过，训练进程 1275389 在 GPU 2 为 U 星地视图分配 1.54 GiB 时仅余 1.09 GiB，CUDA OOM。0 轮，未预测，未评分。保留 r01 产物，由独立 r02 同种子重启，保持逐包归一化和模型训练规则。
