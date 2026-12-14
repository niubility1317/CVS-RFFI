# 三分支协同波形恢复与 PAMF 联合训练

[逐行配置](experiment.json) · [运行事件](events.jsonl)

## 研究设计

单种子 2026122611。两侧单独从零训练结构相同、参数量 822,066 的恢复器。主分量为时变主响应与镜像、无新增噪声观测和剩余不确定度、原包一阶细节。展开六轮共享参数的联合求解。输入仅限当前包。时移候选同时包含 0 和 24 附近的抽头，以训练模拟器时延监督时间坐标。训练保留相同接收机内配对的共同模拟随机数、实包差分与 15% clean 恒等输入，接收增益随原包变化。差分只作为原包保真辅助量。

R0 在每侧预先从源 U 取 300 个恢复训练外物理包，每台接收机 60 包。各包六景、原输入／精确减扰／精确算子／两者，读出与同包 clean 预测一致数，仅作诊断。原 F 可在其历史源 U 训练中见过这些包。R3、R6、R9 分别固定后用相同源回放做八种分支撤除，记录保持数及 NMSE。

两侧源数据与方法、版本、种子、运行命令及权限见逐行配置。WiSig 按 Main F0 合同直接读取训练 L 6300 与 U 56700。LoRa 使用原生 Full 训练 L 2800 与 U 25200。仅本任务 R9 的有标签损失及匹配对照读取 L 身份。固定 WiSig Main 三视图 E50 和 LoRa 六段同构 E112，两侧各自原生默认头。核实了训练角色 ID 和顺序、隐藏 U 身份及源域冻结祖先。无跨数据集参数继承。历史模型和旧 V18 保持原状。

每侧共同物理预训练 12000 步，从该状态独立分叉各 6000 步，重置优化器。R3 保持波形目标，R6 加本侧冻结 PAMF 最终嵌入及 soft logits 指导，R9 另加联合 F 和一套同预算无恢复器直接增强 F。R9 使用原 F 副本与默认头，固定 Sinc 和归一化统计，L clean CE 加 0.68 倍配对受扰 CE，U 取冻结教师 clean 置信度至少 0.95 的伪标签。属于联合微调，不重放原预训练日程。无目标调参或条件取消行。

## 发布参数

- 执行提交 4ff6b0918d529269325a92636c4d94800937d1a2，N607 的 /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off, local C:/Users/lh594/.conda/envs/ssr-gpu/python.exe。唯一调度入口位于 /home/szu2070436088/2510044040/CV-SincNet/releases/20261214-phase1-iq-joint-r0369-wisig-lora-s2026122611-r01-release。
- cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261214-phase1-iq-joint-r0369-wisig-lora-s2026122611-r01-release && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py > controller.log 2>&1 < /dev/null & ; local C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 -B -u E:/codex/home/worktrees/iq-joint-20261214/CVS-RFFI-repo/experiments/iq_joint/collect.py
- GPU 0–7, >=12500 MiB free, less than two Python GPU processes before admission, one own worker per card, other users untouched。全局技术错误时停止新派发，保留所有产物及其他健康任务，性能不触发停止。
- 运行目录 /home/szu2070436088/2510044040/CV-SincNet/runs/20261214-phase1-iq-joint-r0369-wisig-lora-s2026122611-r01，本地 E:/type10-7/local_artifacts/20261214-phase1-iq-joint-r0369-wisig-lora-s2026122611-r01/。保留日志、配对源缓存、训练模型、完整预测、逐景 CSV、按分组的指标和对照。
- 发布前检查原生双长度、实线性伴随、跨包独立、协议拒绝和缺景拒绝。独立 P0/P1 检查指出的 NumPy 索引风险已修复，真实源冒烟包含联合损失路径。

## 测试口径

每个末端行冻结后独立执行两侧各自七景，WiSig Main 126000 跨接收机与 42000 跨接收机跨日，LoRa Full 15 台各 2000 个物理包。R9 除冻结头原始与恢复，还含联合头原始与恢复、匹配直接增强对照。每行所有读出齐全后，独立进程读取真值，WiSig 在 N607、LoRa 在 Windows 原始归档评分。六景准确率按等样本数汇总，各景 Macro-F1 等权。对照净纠错、clean 损伤、分场景及收发机差值，已曝光模拟基准。第一轮仅检验固定单种子，不据测试分数选模。

## 终态

两侧真实源检查时同名 model.py 遮蔽历史 PAMF，调度器停止，零训练零目标。保留日志。替代运行 20261214-phase1-iq-joint-r0369-wisig-lora-s2026122611-r02
