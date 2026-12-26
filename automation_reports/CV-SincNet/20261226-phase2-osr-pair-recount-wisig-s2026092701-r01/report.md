# OSR r17 与 r16 跨轮新增误收独立更正

- run_id：`20261226-phase2-osr-pair-recount-wisig-s2026092701-r01`
- group_id：`phase2-osr-continual-wisig`；类别：`cvs`；阶段：`Phase2-OSR-source-development`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

仅修复跨轮 24 行新增误收字段，原始文件、模型、预测、总体指标和门限不变。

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

## 更正范围与预登记

当前项目独立 OSR 评分修复，唯一 owner OSR。执行提交 `c737420fc4a2516ae39be31d88770b9e1723c340`，N607 CVS-RFFI Python 3.10.19，CPU 单进程，关闭可见 GPU。工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase2-osr-pair-recount-wisig-s2026092701-r01-release`，新输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261226-phase2-osr-pair-recount-wisig-s2026092701-r01`。

```sh
env CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:code /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.osr.recount configs/osr_recount.json
```

r17 原始跨轮代码把当前和对照同时接受的未知计作新增误收。通过原总体 FAR、样本数和纠回条数独立复现 24/24 行净额不符。范围限 r17 主版相对 r16 的 restored_update、joint_update、change_update，4 阶段和 2 种提名，修正 added_unknown。其余 112 行和 24 行其他列必须与原始值一致。当前减参照的误收变化必须等于新增减纠回。先完整校验 r16 和 r17 两套全部冻结预测，再按 r02 原真值不透明 ID 做独立配对。p2_min_v1、VALIDATED_ONCE 与既定角色不变。没有训练、拟合、参数改动、重新预测或新测试样本。独立评分目录保留原始数字与校正值，禁止写入旧运行。无模型加载，原始预测对应的真实权重检查继续有效。

检查重复及不匹配 ID、预测不完整、参考标签或提名不一致、原错误模式不符、净额不守恒即退出。原缺陷已通过回归例和 512 个穷举集合对照验证，6 项定点测试通过。预期生成 summary/pairs.json、summary/audit.json 和日志。

包大小 578130 字节，SHA256 `b05e86ddec71c5a8fabd0a7ceba95a2f50054a3d8603e1ca14315a6714ac178e` 两端一致，编译通过。

PID 1437399 的实际命令和发布目录匹配，CPU 独立评分先记录 PAIRED_INPUTS_VERIFIED 8 8 1728，再记录 RECOUNT_COMPLETE 136 24。

## 核验结果

已在 N607 对照两轮各八个冻结预测文件后计算。取回全部 136 行与原表逐字段比对，唯一差异为 24 个 r16 跨轮对照的 added_unknown。以两轮原总体未知误收率乘对应未知样本数，逐行独立重建误收总数，前后差均与新增减纠回一致。原始配对文件保留作追溯。26 类时相对 r16 change_update 从 284 到 321，实际新增 54、纠回 17。原字段 267 是共同误收。

[正确配对表](results/pairs.csv) · [修正前后数字与净额](results/audit.csv) · [主实验](../20261226-phase2-osr-continual-wisig-s2026092701-r17/report.md)
