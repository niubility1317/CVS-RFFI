# Native fused runtime exact recognition parity and latency comparison LoRa technical replay

- run_id：`20261201-phase1-unified-native-speed-source-s2026120261-r02`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Use the formal model and original raw protection. Reuse the three adjoint innovations and then capture the same compute using CUDA Graph at each fixed native shape.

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

## 同权重原生加速结果

N607 运行 VERIFIED。两侧复用同一冻结权重、原始波形保护规则、三次先验和六次 CG。逐阶段复用已经计算的反投影残差，固定形状 CUDA Graph 把恢复器的有效性检查聚合到回放边界，输出保留独立存储。原识别器在恢复器外用于逐包比对。

LoRa 补跑以旧 W24 识别器兼容的 no_grad 进行得分比较。WiSig 直接复用原 r01 完整行。每侧 128 个独立源 U 物理包和全部七景共 896 条判决，在残差复用和 CUDA Graph 两条执行路径上分别逐包匹配原版。LoRa 最大复数 IQ 差为 0，WiSig 最大为 1.2554e-5，低于预登记值 5e-4。未更新参数、未读取源 V、源 U 真实 TX 或目标。

### 恢复器同步时延

单位为毫秒。原流程、复用和 CUDA Graph 每个形状各预热 6 次，再轮换顺序测量 36 次。表格给出中位数／P95，含输出所有权维护和完成同步。

| 数据集 | 批量 | 原流程 | 复用残差 | 复用加 CUDA Graph | 中位数加速比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa | 1 | 94.33／110.66 | 93.92／103.47 | 15.95／16.19 | 5.91× |
| LoRa | 8 | 105.38／124.08 | 96.53／121.79 | 60.81／61.70 | 1.73× |
| WiSig | 1 | 101.75／129.40 | 83.31／114.29 | 15.57／23.41 | 6.54× |
| WiSig | 32 | 127.95／143.57 | 100.84／112.96 | 49.29／62.71 | 2.60× |

LoRa 批量实测为 B8。原登记指标说明曾将 LoRa 大批量写为 B4，提交代码及计时产物均为 B8。WiSig 大批量为 B32。以上计时范围是恢复器 G。

LoRa B1 首次图热身／捕获耗时 0.296／0.386 秒。全进程峰值 CUDA tensor 分配为 227.1 MiB。
WiSig B1 首次图热身／捕获耗时 0.276／0.333 秒。全进程峰值 CUDA tensor 分配为 75.3 MiB。

逐景数值及其他批量的全部时延和首次静态图开销见原始评分记录。
