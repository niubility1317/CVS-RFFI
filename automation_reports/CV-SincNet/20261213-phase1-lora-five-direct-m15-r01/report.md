# LoRa 五种对照三种子跨接收机直接识别

- run_id：`20261213-phase1-lora-five-direct-m15-r01`
- group_id：`phase1-lora-five-formal`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态为 RUNNING，已完成 13/15 组对照的独立评分。

## 目的与对照

5 种既定对照，10 次从零训练，5 份冻结权重补测，逐行完成 clean 及六种仿真。PAMF 复用原三种子 full_native 直接预测。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

截至 13 行评分时，DRIFT、IB-RFF、SDG、原作者方法各完成三个种子。RIEI 原 702 完成七景评分，701 和 703 按固定日程训练中。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 发布前登记

运行代码 `29779e683eead2037908924ed784cd837bc48bf8`，工作树 `E:/codex/home/worktrees/lora-five-20261213/standard_ce_baselines_20261010`，N607 的 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261213-phase1-lora-five-direct-m15-r01-release`，解释器 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python`。执行命令、各行预测和配置路径见 experiment.json。直接识别共 5 × 3 行。PAMF 仅使用原 W24 的 full_native/direct 预测。外部识别器均取 8192 点完整原生包，作者模型使用信道无关谱图。源增强缓存路径的 w24sat 指全长 IQ 的信道生成版本，未使用 PAMF 的窗口化输入。

原 702 冻结来源已逐项核对，与 701、703 使用相同源 L/U/V、隐去 U 的 TX 标签和源域选择规则。两份新种子从零训练。原目标集已暴露，五个版本在既有成绩公布后指定。保持旧种子原 clean 预测，补齐相同接收机上六种模拟。每行完整冻结后在本地隔离进程按原始映射评分。

按各卡可用显存和进程容量并行，最多一条本任务 GPU 工作进程。RIEI、SDG、DRIFT、IB-RFF、作者最低空闲显存依次为 6200、5000、4700、3300、3100 MiB。RIEI 空闲显存达到 13900 MiB 时省去激活重算。固定源 L 的归一化结果常驻显卡。全长模拟使用一个共享盲测缓存。协议、输入、非有限值或进程技术失败停止新派发，保留已有工作，其他任务保持运行。

本地协议负测、全长输入缓存一致性、PAMF 预测完整性、独立 P0/P1 审查与 N607 预检通过。启动第一步只用真实源输入和已冻结的 RIEI 检查点。

## 2026-12-13 运行读回

**VERIFIED**。发布前重复查询 GitHub 时两次连接超时，均发生在打包之前。已核实本地 HEAD、此前独立读回的远端 OID 及上游引用相同，远端运行目录和归档均不存在。通过项目 publish.release 以同一提交发布，实际调用见 `E:/type10-7/local_artifacts/20261213-phase1-lora-five-direct-m15-r01/publish_verified.py`（在工作树根目录以项目 Python 标准输入执行）。传输校验和远端编译通过。

N607 调度器 PID 2334890。RIEI 源域试运行通过，目标读取为 0。GPU 7/0 运行 RIEI，5/1 运行 SDG，3/2 运行 DRIFT，4/6 运行 IB-RFF，各对按 701、703 排列。已核对工作目录、命令行、父进程、显卡、实际 2×8192 输入、PL 阈值 0.95 和全部 8 条首轮日志增长。两份作者模型等待空位。公共六景 CPU 缓存进程 2335328。独立本机评分器 PID 44956。启动证据见 `E:/type10-7/local_artifacts/20261213-phase1-lora-five-direct-m15-r01/all-8-epochs.txt`。

## 首批独立评分

5 个旧种子的 clean 正确数均与既有评分一致。全部新种子保持原预算。PAMF 三份原预测逐景正确数与历史 Full 原生路径一致。DRIFT 六景准确率的三种子离散度较大，三项均保留。最终统一汇总，包含分场景、发射机、接收机与训练时长。
