# LoRa 与 WiSig 共享逐包相位跟踪与整包实增益筛查

- run_id：`20261128-phase1-shared-phasetrack-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

由接收及锚点信号相邻 IQ 变化预测逐包时变相位，结合整包实增益与有界展开先验。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

远端发布 VERIFIED：代码 `f417d4f92925e7db29e8c25d58d382b359cb6637`，单归档本地/远端 SHA 一致、远端编译通过；控制器 4130965、LoRa worker 4130981/GPU 6、WiSig worker 4130982/GPU 4。两侧真实权重源 U smoke 已验证相位、实增益、末先验梯度，PID/CWD、GPU 使用和日志增长已核实；独立 P0/P1 审查未发现阻断问题，相关测试 8 项通过。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
状态 SOURCE_SCREEN_SCORED。共享结构通过当前包相邻 IQ 差估计时变相位，结合整包实增益、1% 有界展开先验与 5% 总修正上限；两数据集独立源 U 教师训练，推理无需教师。源 V 面板反复曝光，固定预测后独立评分。不得用总索引或旧状态证明当前运行。

### 源 V 参考结果

固定已曝光源 V：LoRa b200_1 低城区 32/60，对实增益 34/60 改对 0、改错 2，95% 配对区间 -5 至 0；WiSig RX1 低城区 333/360，对 R17 332/360 改对 5、改错 4，区间 -5 至 +7。两侧 clean 分别 60/60 和 360/360。源域仅作参考；真实目标结果另见 `20261128-phase1-shared-phasetrack-target-pilot-s2026112957-r01`。

共享频谱与相位模块各侧合计 12867 参数，R17 4665073 参数其中最后先验 835842 可训练；另有冻结参考和实增益专家。LoRa/WiSig 源 U 曝光 2000/16000，含 smoke 教师前向 6006/48048；含模拟池训练耗时 1031.73/566.91 秒，显存见各自 `fit.json`。相位模块、频域增益及先验三条梯度均在真实权重 smoke 核实。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。
