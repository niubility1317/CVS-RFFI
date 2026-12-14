# LoRa 星地增强六组独立对照

RIEI-E 继承延迟 30 轮、身份均衡、两步交替算法，训练 200 轮。IB-RFF 按原生两阶段分别 200 轮。各组从零训练，2026092702，FP32，禁用 AMP 和 TF32，原生 8192 IQ，普通 PL 0.95，各阶段最后 16 轮开启，身份标签权限不变。共享 2 份原源域全长增强，按相同信道生成器独立补 6 份。测试使用原比对全长缓存，Clean 和六景各 30,000 包。逐组预测冻结后才本机独立评分。结果与原版及 RIEI-E 对照。

- RIEI-E R1，仅星地 CE=1.0
- RIEI-E R2，仅八份增强
- RIEI-E R3，八份增强，两步更新中解耦 clean/sat 各 0.6
- IB-RFF I1，仅星地 CE=1.0
- IB-RFF I2，仅八份增强
- IB-RFF I3，八份增强，阶段二 HSIC clean/sat 各 0.02

- 代码 797fb8319ef4aa040084dd981006c1271c1df37c，E:/codex/home/worktrees/lora-five-20261213/standard_ce_baselines_20261010。远端 /home/szu2070436088/2510044040/CV-SincNet/releases/20261214-phase1-lora-riei-ibrff-sat-s2026092702-m6-r01-release，/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python。独立发布检查无 P0/P1。首步真实源检查不使用目标。
- GPU 0–7 每卡一条本任务，已有训练计入两进程，R 至少 12600 MiB，I 至少 6000 MiB。共享 12 CPU worker 生成新增 6 份源模拟。 源 smoke、协议、非有限值、训练或预测技术失败停止派发，保留当前运行及产物。性能不触发重跑。
- 发布 C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 - < E:/type10-7/local_artifacts/20261214-phase1-lora-riei-ibrff-sat-s2026092702-m6-r01/publish.py (cwd E:/codex/home/worktrees/lora-five-20261213/standard_ce_baselines_20261010)。评分 C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 -m experiments.pamf_lora_main.sat_six collect E:/type10-7 "G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers"。
- 输出 /home/szu2070436088/2510044040/CV-SincNet/runs/20261214-phase1-lora-riei-ibrff-sat-s2026092702-m6-r01，E:/type10-7/local_artifacts/20261214-phase1-lora-riei-ibrff-sat-s2026092702-m6-r01。F 含每轮日志与冻结点，predictions 含 105 个向量每组，readout 含逐组 scores 文件和 comparison.json。

## 启动核实

VERIFIED。两种网络原型均通过真实源域检查。增量 16,800 包已就绪。六组均已记录训练轮次，排队 0 组。R1、R2、R3 使用 GPU 4、2、5，I1、I2、I3 使用 GPU 1、0、7。按用户要求核实启动后停止主动监控。后台逐组执行冻结、七景预测及独立评分。启动证据在 E:/type10-7/local_artifacts/20261214-phase1-lora-riei-ibrff-sat-s2026092702-m6-r01/growth.txt。
