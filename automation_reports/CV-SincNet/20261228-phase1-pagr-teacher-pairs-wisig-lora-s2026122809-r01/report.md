# PAGR 大教师双侧源域交叉重放预生成（周期 0）

- run_id：`20261228-phase1-pagr-teacher-pairs-wisig-lora-s2026122809-r01`
- group_id：`phase1-pagr-teacher-aligned-pairs`；类别：`data`；阶段：`Phase1-data`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：FAILED

## 目的与对照

提前制作 WiSig 与 LoRa 两套补偿后训练对，完整六次遍历。只使用源 L_s 与 U_s，按物理 ID 对齐。四包共传播、独立传播、随机第三视图。只做 CPU 预计算，无训练、预测、评分或模型加载。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

未完成分片。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 预计算预登记

本次只构建训练样本，不加载模型、训练或评分。两个源池的 IQ 与身份记录按原始物理键对齐。6 次遍历各含每包 3 个独立噪声视图，目标 1,134,000 和 504,000 条。WiSig 使用已发布的 E 版生成器，LoRa Full 使用原生全长生成方式，分别保留 [24,280) 和 [24,8216)。输出在训练端追加的移位量为 0。

本地合成两侧各 6 轮配额检查、打乱后矩形复核、非法角色格、6 景各两个噪声下的长度与无噪声分量检查均通过。对照源清单与实际存储索引，确认 WiSig 两种顺序不同，必须回填存储行。N607 发布归档比对和 9 个文件编译通过。

代码 597d7edbd0abdb85c3af6220b097b9237d270275，执行目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261228-phase1-pagr-teacher-pairs-wisig-lora-s2026122809-r01-release。只用 CPU，48 个低优先级单线程进程。若角色、尺寸或对齐错误、分片输出冲突或数值异常，停止本次构建并保留产物。

~~~text
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 nice -n 12 /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -B -u -m experiments.pagr_teacher_precompute --project /home/szu2070436088/2510044040/CV-SincNet --tail-dir /home/szu2070436088/2510044040/CV-SincNet/releases/20261228-phase1-wisig-crop24-cde-m3-r01-release --output /home/szu2070436088/2510044040/CV-SincNet/runs/20261228-phase1-pagr-teacher-pairs-wisig-lora-s2026122809-r01 --seed 2026122809 --cycle 0 --workers 48
~~~

## 技术停止

FAILED。WiSig 已生成清单，worker 初始化因缺少 sys 导入抛出 NameError。经核对 PID 4144840、命令、目录及失败日志后仅停止该构建父进程。同 run 活动进程复查为 0，日志停止增长。保留原目录，后续新版本使用 r02。
