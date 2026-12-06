# Practical 重叠短时谱修正与冻结源 V 缓存

- run_id：`20261202-phase1-unified-practical-overlap-spectral-source-s2026122181-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fit one common local spectral head. Check in-phase vs complex edits and verify exact historical scores under reuse of complete branch outputs.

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


## 源 V 缓存实测与重叠窗结构评分

**VERIFIED。** 两侧冻结完整分支，复用同合同的合法源 U 缓存。用同一个 12,482 参数频谱头分别训练 360 步。两侧原生接口保持为 `complex64 [B,8192]` 和 `float32 [B,2,256]`。在强分支谱上使用 64 点平方根 Hann 窗和 32 点步长。两条完整分支和接收 IQ 的局部幅度、复相关共同决定频谱修正。两项新读出共用一份权重，第一项只用与强分支谱同相的分量，第二项添加正交分量。时域重叠相加，修正量受原强分支包 RMS 的 12% 限制。

### 七景预测缓存和重放计时

源 V 缓存在训练权重冻结后生成，逐景保存原接收 IQ、同包完整强分支和另一完整分支，并记录原物理 ID 顺序、场景、冻结主干与观测来源。LoRa 1,200 包、WiSig 1,800 包，均覆盖 Clean 加六个 Practical。缓存重载后用原时滞滤波头重放两个旧读出，两侧 **42,000 条旧分类判决逐条匹配**。13 个归档读出随同原 ID 顺序复用。新频谱头通过已建立缓存执行两种读出，预测冻结后才由独立 CPU 进程读取源 V 真值。

| 数据集 | 首次建缓存（秒） | 七景缓存加载（秒） | 重放相同旧双读出（含缓存加载，秒） | 上轮完整旧预测（秒） | 新双读出（含缓存加载，秒） |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa | 78.25 | 1.01 | 103.57 | 162.45 | 101.10 |
| WiSig | 15.70 | 0.15 | 10.06 | 26.26 | 9.41 |

旧预测与缓存重放均在 N607 使用 LoRa GPU5、WiSig GPU7 和 B8／B32 批量，具体主机负载随运行变化。复用时间为本轮服务器暖读测量。首次建缓存时间在表中单列。新头两侧训练时间为 52.29／25.97 秒。

### 同包准确率与分组

| 读出 | LoRa 对完整实增益 Clean／六景／低城区净差 | WiSig 对完整 R17 Clean／六景／低城区净差 |
| --- | ---: | ---: |
| 仅同相幅度 | +1／+1／−2 | 0／+4／0 |
| 完整复数 | +3／0／−1 | 0／+17／+4 |
| 完整复数相对同相幅度 | +2／−1／+1 | 0／+13／+4 |

六景净差按包景计数。LoRa 完整复数低城区改对 6 包、改错 7 包，其中 5 包为两条原路径均错后新增的纠错。WiSig 低城区改对 26 包、改错 22 包，其中 25 包为两路均错后的新增纠错。WiSig 完整复数相对强分支的六景 95% 配对区间为 −0.0463 至 +0.3704 个百分点，源发射机类别 3 的低城区下降 5.1195 个百分点。LoRa 完整复数相对强分支六景的区间为 −0.1944 至 +0.1944 个百分点。两种读出均未达到共同源域晋级线。训练中源 V 读取、源 U 真实 TX 读取和本轮目标读取均为 0。

此前重点接收机复核已将 WiSig 14-7、8-8 和 LoRa N210-2、N210-3、Pluto-2、RTL-4 固定登记。该复核仍对应当时冻结的同包配对版。[LoRa 源域独立评分](artifact/readback/lora/source-scores.json) · [WiSig 源域独立评分](artifact/readback/wisig/source-scores.json) · [精确重放与时间](artifact/readback/verified-summary.json) · [上一轮直接预测](project:/automation_reports/CV-SincNet/20261202-phase1-unified-practical-lag-filter-source-s2026122171-r02/report.md:32) · [正式重点接收机复核](project:/automation_reports/CV-SincNet/20261202-phase1-unified-practical-priority-rx-s2026122161-r01/report.md:32)
