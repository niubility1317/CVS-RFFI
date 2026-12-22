# PAGR-Net 双数据集恢复阶段、逐包增益和训练消融

- run_id：`20261223-phase1-pagr-ablation-wisig-lora-m58-r01`
- group_id：`pagr-bag42-paper-ablation`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 启动核验为 RUNNING。后续状态见 [events.jsonl](events.jsonl) 和末尾记录。

## 目的与对照

每侧 11 个 A/B 新读出与 6 个独立同预算学生的 18 个读出。共 58 个新增输出，各配三份原始 PAMF，合计 174 组七景评测。两侧各自 A0、A7 从已冻结的原稿条件主表复用。每个训练或校准组独立冻结，完成后自动进行全量预测和真值侧评分。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
[实时进度](E:/type10-7/local_artifacts/20261223-phase1-pagr-ablation-wisig-lora-m58-r01/progress.md) 每 3 分钟通过独立短连接更新。各作业组完成评分后，回收逐种子表、分组表、增益分布与成本记录。完整的训练权重、原始预测和日志留在 N607。

## 结果与覆盖

按 WiSig、LoRa 分组输出。预测文件按作业、识别器种子、场景和原始物理记录对齐。每个作业独立评分，汇总文件为 summary.csv、contrasts.csv、gain_distribution.csv、costs.csv 和 report.md。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## RUNNING

N607 VERIFIED。2026-12-23 01:25，执行代码 a1c1c2d68，控制器 PID 1425782。两侧同源 BTL1、BAG42 无查询检查通过，主干冻结保护正常。LoRa C0 至 C5 在 GPU 5、7、3、6、2、4，训练 PID 1426530 至 1426535，均从第 1 步推进至第 10 步。LoRa 增益校准在 GPU 1，WiSig 16 片校准完成，GPU 0 已进入 AB 全量预测。已核对发布归档、编译、父子关系、命令、工作目录、显存和日志增长。详见[执行矩阵与分析](matrix.md)。

## ANALYZED

所有 14 个训练或校准作业组已完成七景预测及评分。[WiSig 结果](wisig/report.md) · [LoRa 结果](lora/report.md)
