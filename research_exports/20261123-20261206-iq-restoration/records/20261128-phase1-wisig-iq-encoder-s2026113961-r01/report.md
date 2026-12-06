# WiSig self-supervised IQ encoder guided mixture

- run_id：`20261128-phase1-wisig-iq-encoder-s2026113961-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train source-U IQ packet encoder with same-packet clean/perturbed contrast, freeze it, then train global DURA/R17 mixture with its representation loss.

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

## 启动核验

N607 GPU7 dispatcher 593881、worker 593969；真实源U batch20两阶段首步独立审查通过：自监督IQ编码器梯度有限非零，冻结后表征损失可向频率混合网络传梯度、编码器参数冻结，峰值228468736字节；训练不读取既有识别器、TX、V或目标。编码器1500步后固定，再训练恢复混合1500步，目标筛查s3969。归档 VERIFIED、编译 PASS。
