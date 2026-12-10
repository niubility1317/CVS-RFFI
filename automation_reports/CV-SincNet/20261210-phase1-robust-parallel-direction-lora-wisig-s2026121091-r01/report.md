# 保守收益估计与局部形状保护

- run_id：`20261210-phase1-robust-parallel-direction-lora-wisig-s2026121091-r01`
- group_id：`evidence-conditioned-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

在独立WiSig和LoRa源域中分别训练验证保守四分位收益、局部形状保护及同域冻结旧版。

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


## 独立的源域结果

两侧各 600 个新物理源 V 包，六类 practical 共 3600 条。WiSig 原 DURA v1.0 正确 3391 条，原签名否决版 3389 条，保守收益否决版 3388 条，形状否决版 3387 条。LoRa 正式原生实增益正确 3007 条，原签名否决版 2991 条，保守收益否决版 2993 条，形状否决版 2987 条。两个新门控均未超本侧主基线。形状版增加配对波形收益但 LoRa 形状恶化窗口仍多，术语“波形改进”不替代身份准确率。训练和预测复用原记录。评分运行库的 NumPy 桥接问题在读取源域真值前中断，改用 NumPy 计算等价局部形状指标后只补评分，提交 ad748dbf1990284c57bd20c025278fdc06c15592。
[WiSig 独立评分](E:/type10-7/local_artifacts/20261210-phase1-robust-parallel-direction-lora-wisig-s2026121091-r01/wisig-score.json) · [LoRa 独立评分](E:/type10-7/local_artifacts/20261210-phase1-robust-parallel-direction-lora-wisig-s2026121091-r01/lora-score.json)。
