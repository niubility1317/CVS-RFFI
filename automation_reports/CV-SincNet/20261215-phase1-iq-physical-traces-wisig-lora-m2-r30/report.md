# 十二份源域观测的精确信道轨迹

**2026-12-15 数据更正。** WiSig 的 IQ 与元数据存储顺序不同。早期 R9 和 r32 的 WiSig 联合训练使用了错位的有标签身份，相关结果撤回，仅保留技术记录。未读取身份的 WiSig 组保持同域，模拟分组与真实接收机存在错位。LoRa 未受此问题影响。[原因及修正范围](../20261215-phase1-iq-aligned-joint-wisig-m6-r34/binding.md)。


[对照结果](comparison.md)。两侧十二份观测全部精确重放，波形最大绝对差为 0。

[数据记录](experiment.json) · [执行事件](events.jsonl) · [原十二份受扰观测](../20261215-phase1-iq-many-wisig-lora-m10-r17/report.md)

在 N607 上按 r02、r17 的原始接收机、配对、随机种子、仰角、边界和接收窗口重放。WiSig 62,700 个包，LoRa 27,700 个包。仅使用本侧训练源，排除各自留出的 300 个 U，不读发射机标签和任何测试输入。两侧各自 S3 仅用于无查询实际权重检查。

每 64 个接收采样点汇总三径复系数、三径时延、镜像与主路径共轭之比、信号和新增噪声功率、残余频偏、增益、遮挡比例。记录分块平均值，不以均值代替完整逐点卷积算子。每份观测的接收波形和去除新增噪声后的波形与训练缓存逐点核对，最大绝对差超过 0.000002、数据不匹配、非有限或技术异常时停止该侧并禁止读入残缺输出。

提交 4e40205005908a2790fbc072ad3e5b11e76ac2c9，工作目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-physical-traces-wisig-lora-m2-r30-release，输出 /home/szu2070436088/2510044040/CV-SincNet/runs/20261215-phase1-iq-physical-traces-wisig-lora-m2-r30。每侧单独保存 trace.npy、complete.json 和日志，全部完成后保存 remote_complete.json。WiSig 8 个 CPU 进程、LoRa 14 个，关闭 CUDA。此阶段只准备训练监督数据。

执行 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-physical-traces-wisig-lora-m2-r30-release; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu physical_traces.py > controller.log 2>&1 < /dev/null &`。
