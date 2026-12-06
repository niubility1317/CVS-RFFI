# LoRa frozen real-gain and two fusion B1 latency

## 测速预登记

在 s4745 的同卡交错 B1 测时矩阵上增加独立原生实增益路径，并保留含 R02/R07 作用估计的融合包装器路径；两者在合法源 U 包上先核对输出一致。相位保持和已探索重训融合均使用各自固定合法权重，12 次预热、40 次交错同步计时；G＋F 包含实际 CPU aperture 和分类。只读取源 U，GPU 可能与其他任务共享。s4745 结果完整保留；命令、路径和停止规则见 experiment.json，commit `b2a82ccc4d9165997013544144defacbf57c8ab5`。

## 实测结果

N607 GPU3，其他任务共享；相近时间上一轮预检 GPU3 利用率约 97%，本轮未单独记录测速时实时负载。FP32/TF32off，输入预加载在 GPU，G＋F 包含 GPU 至 CPU 波形转换、CPU aperture 预处理及冻结 W24 E104 分类。

| 方法 | G 中位数／P95 | G＋F 中位数／P95 |
|---|---:|---:|
| 独立原生实增益 | 13.41／18.02 ms | 42.28／60.94 ms |
| 实增益＋额外作用估计包装器 | 43.05／52.82 ms | 73.14／82.69 ms |
| 相位保持融合 | 117.42／151.56 ms | 151.31／181.04 ms |
| 已探索方案重训融合 | 126.55／154.42 ms | 153.83／188.66 ms |

源 U 输入上独立实增益与包装器实增益输出通过数值一致性检查。独立实增益 325029 参数；已探索融合新增增益 139395 参数，按当前执行路径实际加载的完整对象计 G 为 9794570、G＋F 为 10302159 唯一参数；其中作用估计对象完整加载，含该路径未调用的先验参数。峰值 PyTorch CUDA 已分配 106713600 字节，不是整卡占用。共享 GPU 条件下只能解释为本次实测；各次实验负载不同，不能把 s4745 与本次数字直接当作稳定性能变化。原始数据见 [B1 测速记录](artifact/readback/b1.json)。

- run_id：`20261129-phase1-lora-fusion-b1-s2026114753-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Repeat shared-GPU B1 matrix with additional standalone real-gain path separate from action-estimating fusion wrapper.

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
