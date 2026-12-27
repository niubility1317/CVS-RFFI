# 第 25 轮　恢复网络的双尺度噪声响应

[实验矩阵](experiment.json) · [事件](events.jsonl) · [原 APS](../20261224-phase1-iq-antithetic-wisig-lora-m8-r01/progress.md) · [WNR 的误伤分析](../20261226-phase1-iq-covariance-wisig-lora-m8-r01/overview.md)

原 APS3 在 WiSig 净增 873 次、LoRa 净减 171 次。WNR3 采用相同分档时，比 WNR1 少丢失已有纠回，但其净正确数仍低于 BTL1。新假设是单一扰动强度难以区分稳定曲率和强度相关的非线性失真。参考 [Cook 和 Stefanski 的模拟外推](https://www.jstor.org/stable/2290994)，从同一观测的对称扰动估计恢复波形随额外噪声方差的变化。在单次接收假设下，实际噪声方差未知，本轮使用谱能量下四分位估计并按原包 RMS 的 20% 限幅。

两方向固定复噪声各取正负扰动，额外方差为 1、2 倍，连同原包共 9 次 BTL1 前向。先投影去除与原输出平行的共同复增益。两方向的平均偏移记作 d1、d2。局部 33 点内，以两倍实内积除以两者能量和并裁到 [0,1] 计算方向一致度 u 与尺度一致度 v，后者比较 d1 与 d2/2。设偏移服从 at+bt²，则 −d1+(d2−2d1) 为 t=−1 的二次外推。实际线性项为 −d1，二次版加 v(d2−2d1)，二者均乘 uv。平滑限制改动 RMS 在原恢复值的 4% 内。有低噪声保护时，再乘 s²/(s²+0.04²)，s 为估计噪声相对 RMS。更改量为零时输出保持 BTL1。

| 模型 | 额外方差二次项 | 低噪声保护 |
|---|---|---|
| NSE0 | 关 | 关 |
| NSE1 | 开 | 关 |
| NSE2 | 关 | 开 |
| NSE3 | 开 | 开 |

若 NSE3 对 NSE2 无净提升，或对 NSE1 的干净误伤没有缓解，对应假设缺少支持。保留原 APS3 作方法对照。仅 NSE3 在两侧受扰六景均严格超过 BTL1 的 159,934、28,442 次正确，或均达到 85% 时进入全量配对复测。最终判据为 WiSig residual 跨接收机和 LoRa Full 受扰六景合并准确率的三份 PAMF 均值各 ≥85%，WiSig 同时跨日另报。

## 来源、计算和权限

两侧均为 8,876,052 参数，采用原 BTL1 同侧权重和已核实的 LCF1 至 BTF23 继承链。沿用原 APS 的输入、种子和方向，历史选型有开发曝光。每侧独立冻结主干，新增两个定长向量，无新训练或阈值拟合。每侧 300 个源 U 仅作留出诊断，按 5 台接收机与 3 个冻结读出逐一检查。不读 U 身份，不以目标数据训练。实际部署只输入当前包，输出等长复数 IQ。WiSig Main 25 MHz 256 点、LoRa Full 1 MHz 8192 点。固定 20% 面板各 33,600 和 6,000 包，评测识别器分别为 2026092701 和 2026092702。每行七景预测全部固定后独立 CPU 评分，保留分场景、干净、逐设备、配对纠回误伤、时延与计算开销。

提交 `edcbdf7fb088e702de425e0162808de65c73df30`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase1-iq-extrapolate-wisig-lora-m8-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261226-phase1-iq-extrapolate-wisig-lora-m8-r01`。14 项任务、8 行。N607 4–7 first then 2,3,0,1. Shared reservations under per-card locks. OSR priority. WiSig/LoRa 5900/8900 MiB plus 1536 MiB safety. Two CPU scorers. FP32，TF32 关闭，先以正式批量和真实权重执行无查询冒烟。输入、协议、输出碰撞、技术失败、非有限或预测缺项时停止新派发并保留所有产物，其他工作保持原样。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase1-iq-extrapolate-wisig-lora-m8-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu noise_extrapolation_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 启动读回

N607 VERIFIED。两侧已完成真实主干、源端 PAMF 无查询冒烟。控制器 PID 1299686。确认命令、工作目录、父子关系、显存和日志增长。 归档比对及远端编译通过。发布时 SCALR R22 和 OSR R06 使用各自独立版本，REC 沿用原同侧冻结识别器。

- wisig PID 1300085，GPU 6，已用 550 MiB，日志 544 字节。
- lora PID 1300007，GPU 5，已用 1494 MiB，日志 443 字节。

## 完成记录

N607 VERIFIED。NSE3 的开发面板受扰六景为 WiSig 79.8849%、LoRa 78.4972%，相对 BTL1 净正确数分别变化 +1114、-183。未达到双侧全量复测条件。[分析](overview.md) · [交互比较](compare.html) · [配对变化](changes.csv) · [成本](cost.csv) · [主模型重载](portable_NSE3.json)

## 恢复记录

2026 年 12 月 27 日按用户恢复指令继续原调度器。暂停时已派发的预测在原目录完成，已核实子进程终态、预测文件和完成记录。恢复后仅补充原计划中待执行的独立评分，无重复训练和重复预测。未发现失败行。
