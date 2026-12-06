# Practical 冻结增益与物理分量的等 RMS 重放

- run_id：`20261202-phase1-unified-practical-component-dose-source-s2026122111-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Inspect a fixed stronger native edit without training. Split the existing frozen within-stage coupled trajectory into its gain and physical contributions, and compare the same registered amplitudes under both native interfaces.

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


## 原生波形固定幅度结果

**VERIFIED。** LoRa 1,200 与 WiSig 1,800 个固定源 V 包完成 Clean 和六个 Practical，十项原读出和波形误差逐项保留。两侧先冻结全部预测，再用独立 CPU 读取源真值。目标读取与新增优化步数均为 0。

两侧复用前次冻结的共用两阶段耦合结构和各自权重。将实际求解轨迹上的增益和物理贡献分开读出，两项仍重构实际修正。把总方向分别重缩放至各自强分支 RMS 的 0.5%、2% 和 5%，两个分量单独缩放至 2%。五项在同一个批次中共用一次原生轨迹。真实权重烟测确认分解保持原输出及输入输出契约。

| 数据集 | 固定读出 | Clean 改对／改错（净差） | 六景改对／改错（净差） | 低城区改对／改错（净差） | 六景 95% 配对区间（百分点） |
| --- | --- | ---: | ---: | ---: | --- |
| LoRa | 总修正 0.5% | 4／19（-15） | 45／66（-21） | 10／4（+6） | -0.5972 至 +0.0278 |
| LoRa | 总修正 2% | 5／239（-234） | 137／378（-241） | 30／41（-11） | -4.1667 至 -2.5694 |
| LoRa | 总修正 5% | 5／783（-778） | 206／1430（-1224） | 51／144（-93） | -18.4861 至 -15.6385 |
| LoRa | 实增益分量 2% | 5／296（-291） | 130／422（-292） | 27／37（-10） | -4.9722 至 -3.2361 |
| LoRa | 物理分量 2% | 5／11（-6） | 64／105（-41） | 20／25（-5） | -0.9167 至 -0.2222 |
| WiSig | 总修正 0.5% | 0／0（+0） | 5／5（+0） | 4／4（+0） | -0.0556 至 +0.0556 |
| WiSig | 总修正 2% | 0／4（-4） | 33／21（+12） | 13／12（+1） | -0.0187 至 +0.2410 |
| WiSig | 总修正 5% | 1／7（-6） | 72／54（+18） | 27／25（+2） | -0.0556 至 +0.4074 |
| WiSig | 实增益分量 2% | 0／4（-4） | 30／18（+12） | 11／10（+1） | -0.0093 至 +0.2407 |
| WiSig | 物理分量 2% | 4／0（+4） | 15／22（-7） | 4／11（-7） | -0.1759 至 +0.0556 |

- **LoRa 原实增益对照。** 总修正 0.5% 在低城区净增 6 包，Clean 净少 15 包，整个六景净少 21 次。强度从 0.5% 到 2% 再到 5% 时，六景误改由 66 到 378 再到 1,430 次。2% 物理分量比同强度总修正保留更多原正确判决，七景优先指标仍未通过。
- **WiSig 原 R17 对照。** 2% 和 5% 总修正在六景分别净增 12 和 18 次，配对区间均覆盖零，Clean 分别净损 4 和 6 包。2% 实增益分量也净增 12 次，物理分量净少 7 次。5% 总修正在低城区的最差 TX 组下降 7.1672 个百分点。
- 仅作事后诊断时，五种读出的并集可以覆盖 LoRa 六景 1,189 个原错判中的 254 个、WiSig 579 个中的 76 个。低城区分别为 62／437 和 27／226。合计 1,491／69 个原本正确的包景至少被一个读出改错。以上数字使用冻结后的源真值统计，部署时并无该逐包选择能力。
- LoRa／WiSig 五项共用图的七景 GPU 预测用时为 251.91／27.63 秒。两侧均无一档达到完整源域晋级标准。

[五项同包判决与分组证据](artifact/analysis-evidence.json) · [LoRa 独立评分](artifact/lora-source-scores.json) · [WiSig 独立评分](artifact/wisig-source-scores.json)
