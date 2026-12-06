# LoRa PAMF-Tri 原始 IQ 分辨率 192/256/384/512

- run_id：`20261125-phase1-lora-pamf-tri-iq-aperture-m4-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

固定 10 类、5 源 RX、六 chirp 和 seed 2026092702。同一物理包、同信道实现、同一段 1 ms，在 1 MHz 原始采集或原生速率模拟后的输出上独立抗混叠重采样至 192/256/384/512 点。源 L 2800、U 25200、分层源 V1200。所有行四轮 352 步，U 批量 32。N607 四行，本机对照 256/384。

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

## 范围调整

用户切换至 clean。精确核实并停止旧波形准备进程及独立评分，已产生的缓存和原始数据保留。
