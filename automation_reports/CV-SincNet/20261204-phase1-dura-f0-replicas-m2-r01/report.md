# 论文补充：主划分独立重训 DURA 两种子及三识别器配对

- run_id：`20261204-phase1-dura-f0-replicas-m2-r01`
- group_id：`phase1-dura-f0-replica-variance`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

F0相同合法L/U源数据，从零训练两个DURA八阶段谱系，与原DURA共同接三个冻结PAMF种子。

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

## 训练与完整测试

在原 Main split 的 6300 条 L_s 和 56700 条 U_s 源 IQ 上，从零训练两个独立 DURA 谱系，G 模型种子为 2026092702、2026092703。各谱系依次训练 coarse、action、R17、R38、R44、R46、R65、R69，均为每阶段 E20／4940 更新，累计 39520 更新。两谱系共用已固定的源波形对，模型初始化和源样本次序随 G 种子变化。每个阶段只继承同一 G 谱系的上一阶段，训练过程不读取 TX 标签、识别器或目标。

每个 G 完成冻结后，自动对 cross_rx 126000 和 cross_both 42000 条物理记录的 clean 加六 practical 视图生成恢复 IQ。两个新 G 分别接原论文三个固定 E50 PAMF 模型，共 6 个 F/G 行；原始和旧 DURA 判决按同一物理 ID 复用。逐行全部预测固定后，由独立 scorer 接入真值，汇总逐景、接收机、发射机、日期、正确率和 Macro-F1。低分保留，不用于选模或重跑。

新的两条从零谱系使用仓库的同契约谱系训练实现；既有原版 DURA 来自历史 R69 源训练实现，两者差异应在论文比较中明确披露。两个新 G 共享源波形与信道实现，其结果反映初始化及训练顺序变化；它们并不代表独立信道实现或此前未见接收机。

N607 每卡本 run 最多一个 GPU worker，其他 owner 的 CUDA 进程计入每卡总数上限 2；每次派发需至少 12000 MiB 空闲显存。源样本真实检查点 smoke 通过后自动训练；源合同、数值或合法预测发生技术失败时停止新派发，保留健康进程和全部产物。

## 启动读回

2026 年 12 月 4 日 22:54（香港时间），远端 **VERIFIED / RUNNING**。执行提交 `e4e49ed89ad6c422bfd81b2f2f76b57724201621`，单次发布归档校验与远端编译通过，真实检查点的四条源 IQ 冒烟通过，目标读取为零。控制器 PID 1826836；G 种子 2026092702 的训练进程 PID 1827104 在 GPU 3，已完成 coarse 阶段第 1 轮、247 次更新，日志记录 TX 标签、F、目标读取均为零。第二个 G 种子等待可用卡位。[启动独立读回](n607_launch_readback.json)
