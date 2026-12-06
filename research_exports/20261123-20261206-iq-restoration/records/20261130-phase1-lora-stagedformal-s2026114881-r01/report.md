# lora 三阶段从头融合七景正式预测

- run_id：`20261130-phase1-lora-stagedformal-s2026114881-r01`
- group_id：`phase1-staged-scratch-dura-real-gain-formal`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Freeze full seven-view candidate predictions after 9000 fixed source training steps, followed by independent truth-last.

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

## 续跑预登记

承接 20261129-phase1-lora-stagedscratch-s2026114833-r01 已冻结 9000 步权重。原预测 run 在前三个 clean 数组生成后，12 个信道子进程陷入锁等待；truth 尚未读取，停止本任务专属进程并保留原输出。锁等待的具体原因未完全确定，源域真实 checkpoint 模拟验证了独立 spawn 子进程可运行；本次只改变子进程启动方式，全部预测在独立目录重做，固定的 15 RX×2000 包×7 景、信道、分类头、权重及评分规则不变。旧 clean 结果仅保留，不作为本轮预测输入。

代码 commit 59c59cc6955b39b9ead630cb1966ea134ece7ddb；N607 普通账号，GPU 候选 1、2、4，空闲显存足够即启动，每 GPU 一个 worker，每 worker 4 个信道子进程；命令、完整路径和产物见 experiment.json。越权、输出冲突、非有限、无法预测或系统性技术故障时停止并保留现场。全部预登记两数据集预测冻结后独立 truth-last。历史目标结果已有曝光。

## 启动失败

spawn 子进程重载 python -m 主模块时，历史包目录优先于当前发布目录，触发 ImportError。旧预测现场和日志保留，未读真值。下一续跑将当前发布目录置于导入路径首位；固定模型和预测矩阵不变。
