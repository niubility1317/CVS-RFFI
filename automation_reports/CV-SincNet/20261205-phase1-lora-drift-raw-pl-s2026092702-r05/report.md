# LoRa DRIFT 原始分离公式单种子 PL

- run_id：`20261205-phase1-lora-drift-raw-pl-s2026092702-r05`
- group_id：`phase1-lora-drift-paper-separation`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

按用户要求保留 DRIFT 原始分离公式，在同一 LoRa 物理划分上补充单种子训练，记录附加损失与原生损失的实际贡献。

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

## 原公式和实际训练设置

按 [DRIFT 论文第 23 式](https://arxiv.org/html/2510.09405) 使用未经归一化和截断的负平方欧氏距离，分离权重 0.02、GRL 权重 1、接收机中心权重 0.01。保留既定 LoRa 输入、源 L 星地 CE 0.5 及最后 16 轮普通 PL（0.95／1）；同模型种子从零训练。其余迁移调整包括 dropout 0.2、Adam 权重衰减 0.0001 和源 clean 噪声。逐轮记录加权原生／星地／PL 损失和特征范数，损失值与梯度贡献分别解释。

该候选基于用户的方法忠实性要求，修正先前归一化分离项；该目标基准与调整版目标分数此前已暴露，报告该背景。

本地真实源 L/U 与星地缓存的 32 包 GPU 检查通过，强制 PL 全接受的分支完成更新并回读 checkpoint，峰值 121082368 字节；正式训练阈值仍为 0.95。原公式及源训练配置隔离等 4 项定向检查通过。

## 远端实际运行（2026-12-05）

发布提交 `3fa42bf590b902f78a583c804179e0cc01f2f0f0`，本地 HEAD 与远端分支一致；单次归档传输 VERIFIED、远端编译 PASS。N607 控制器 PID 3324405，训练 PID 3324599，GPU 4；实际工作目录、命令和日志增长已读回。远端 32 条源样本全接受 PL smoke PASS，峰值显存 118746112 字节。独立本机无窗口评分器 PID 8928。

到第 14 轮，固定 500 源 L／V 样本为 50／500 和 56／500；当轮加权分离项均值 −88.51，TX CE 2.31。原论文权重版本继续，按源域失衡现象独立登记只调整该项权重的 r06。
