# Practical 邻点复数修正与源域缓存读取修复

- run_id：`20261202-phase1-unified-practical-lag-filter-source-s2026122171-r02`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fit one common native lag-filter residual with a real reusable source-U dual-branch and teacher cache; compare same-weight explicit-neighbour ablation.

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


## 实际训练、缓存复用与独立源域七景

**VERIFIED。** r01 已生成两侧源 U 的两个 Practical 视图、完整双路径输出和冻结教师指导，因旧版 PyTorch 的 mmap 文件名参数格式在读回时退出。r02 使用字符串文件名按同一源域数据契约读回，实际从缓存开始训练。两侧首条原 IQ 与原已登记源输入逐值相同，真实权重冒烟通过，保留原生 LoRa `complex64 [B,8192]` 与 WiSig `float32 [B,2,256]`。缓存仅用于契约一致的源 U，新增模拟、冻结双路径准备和缓存写入均为 0。

| 数据集 | 缓存文件 | 缓存读取与搬入 GPU | 含源端烟测与缓存加载 | 360 步训练 | 七景源 V 预测 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa | 1,107,554,668 字节 | 0.492 秒 | 3.402 秒 | 44.761 秒 | 162.452 秒 |
| WiSig | 34,779,564 字节 | 0.042 秒 | 2.085 秒 | 31.221 秒 | 26.262 秒 |

上一轮 LoRa 按相同源域观测配对生成数据及冻结参考共用 185.55 秒。这轮为已生成缓存的服务器暖读，计时覆盖真实源端读取、冒烟与缓存进入 GPU，各阶段分开记录。

### 共用结构的同权重消融

两侧采用同一 8,612 参数的复数滤波头，以两条原完整分支为条件，学习点上修正和强分支的 ±1、±2、±4、±8 点邻点差分。端点复制边界值，恢复结果保持原采样长度，新增编辑的包 RMS 上限为强分支的 12%。每侧使用 2,560 个合法源 U 包，各拟合 360 步。关闭邻点基向量的读出使用同一权重，仍保留模型读取的时滞特征。

LoRa 1,200 和 WiSig 1,800 个源 V 包各完成 Clean 加六个 Practical，十一项归档控制按原物理 ID 顺序复用，两侧完整预测冻结后才读取源 V 真值。

| 读出 | LoRa 相对完整实增益，Clean／六景／低城区净包次 | WiSig 相对完整 R17，Clean／六景／低城区净包次 |
| --- | ---: | ---: |
| 关邻点基向量 | +1／−5／−2 | 0／+11／0 |
| 开邻点基向量 | +3／−3／0 | −1／−1／−9 |

打开相对关闭，六景 LoRa 净增 2 次，95% 区间 −0.1944 至 +0.2639 个百分点。WiSig 净减 12 次，区间 −0.3058 至 +0.1111 个百分点。低城区 LoRa／WiSig 分别多判对 2 包和少判对 9 包。开启后，低城区原两路共同判错的 LoRa 370 包中新增纠正 14 包，WiSig 的 177 包中新增纠正 25 包。相对各自强分支，开启后低城区改对／改错为 LoRa 15／15、WiSig 27／36。最低城区源接收机降幅分别为 RTL-1 的 0.8333 个百分点和 WiSig 源索引 6 的 1.3889 个百分点。WiSig 源 TX 类别 3 低城区下降 7.5085 个百分点。两个读出均未晋级，目标读取为 0。

### 历史重点接收机与产物

上一轮固定复核中，WiSig 14-7 仍相对 DURA 六景下降 6.2395 个百分点，LoRa N210-2 低城区相对实增益下降 1.4583 个百分点。这些成绩来自当时冻结的配对组。当前新头只执行源域验证。保留下一轮的冻结接收机复核口径。

[LoRa 独立源评分](artifact/readback/lora/source-scores.json) · [WiSig 独立源评分](artifact/readback/wisig/source-scores.json) · [实际计时与闭合证据](artifact/readback/verified-summary.json) · [r01 保留的缓存](../20261202-phase1-unified-practical-lag-filter-source-s2026122171-r01/report.md) · [历史重点接收机独立复核](project:/automation_reports/CV-SincNet/20261202-phase1-unified-practical-priority-rx-s2026122161-r01/report.md:32)
