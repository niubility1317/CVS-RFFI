# WiSig DURA prior gain with matched source carrier

- run_id：`20261128-phase1-wisig-prior-matched-s2026114017-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

New real gains within two DURA prior/CG stages trained on 2450 MHz source U residual simulation to match target physical configuration.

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

N607 GPU0 dispatcher 638335、worker 638384；真实DURA/R17和合法源U batch20独立审查通过，2450MHz residual/post_sync/noEQ两源视图可生成，单位增益相对DURA Graph/RR最大误差3.72e−6/2.78e−6，源IQ损失梯度有限非零，峰值329463296字节。源样本资格采用现有2462MHz source cache场景/分位元数据，训练视图重生2450MHz；无F/TX/V/目标训练读取。GPU5/7健康任务保留；归档 VERIFIED、编译 PASS。固定1500步后目标筛查s4025。
