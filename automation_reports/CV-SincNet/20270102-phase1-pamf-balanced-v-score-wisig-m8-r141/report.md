# PAMF R141 补齐 R128 源 V 换库与留二统计

- run_id：`20270102-phase1-pamf-balanced-v-score-wisig-m8-r141`
- group_id：`phase1-pamf-open-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED

## 目的与对照

复用所有冻结预测和原阈值，补齐独立源域统计，单独输出。保持原权重、独立目标评分与预测不变。

## 发布前方案

父任务 [20270102-phase1-pamf-balanced-roster-wisig-m8-r128](../20270102-phase1-pamf-balanced-roster-wisig-m8-r128/report.md) 的八份 E75 学生均按固定预算训练，已在首步通过各自真实 E50 无查询检查。原训练权重、L 阈值、V 预测、原目标七景预测与独立评分均保留。原始发布遗漏 tools/pamf_registration_toggle.py，导致完成普通虚拟设备和合成库预测的评分后，在计算换库时无法导入辅助模块。已用原始归档本地复现。新发布显式打入该文件，启动前检查新包导入，按最小流程做一次定点审查和负例测试。

仅从已结束的父任务读取各行固定的 freeze、predicted、V 七景预测和两个 member_proxy 阵列。原 V 的物理 ID 与记录顺序来自已验证 F0 合同，校准阈值取原 freeze 中的 L 结果。仅检查原任务结果文件是否存在，不加载测试真值、目标分数、模型、支持库、U 标签或训练统计。输出为各行源 V 换库的两个读出各 65 组、39 条切换统计和 V 七景统计。无训练、无重新前向、无更改阈值，无目标重评。全部结果写入本任务新目录，保留父目录。

代码 `368c25e85a0d5ef8e529cba9d30e6534be12b478`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20270102-phase1-pamf-balanced-v-score-wisig-m8-r141-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20270102-phase1-pamf-balanced-v-score-wisig-m8-r141`，使用 N607 CVS-RFFI 单线程 CPU。父任务或预测不全、阶段或角色错误、重复输出、非有限和评分失败立即退出。完成八行即止。

```
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.:code /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_open_ground.complete_validation configs/pamf_transfer_141.json
```

## 启动核实

VERIFIED 带辅助模块的实际归档在本地独立导入正确，远端单归档比对和编译通过，进程 2173686，CWD、命令、源目录和 CPU 模式已核实。首行源 V 三份统计写出，日志 32 至 124 字节。

## 恢复结果

VERIFIED。8 行均已补齐原始缺项。使用 7 个视图和 2 种读出，共 112 个 V 结果、1040 个注册库条件、624 个角色切换结果。读出变化不影响原始六类分类头。原训练、预测、其他已完成评分和父目录均保持原样。无更新、无目标数据重放，独立汇总保留至[本次 V 统计](results/metrics.csv)。两项读出的换库分组和正式七景结果见[原始行记录](../20270102-phase1-pamf-balanced-roster-wisig-m8-r128/report.md)。
