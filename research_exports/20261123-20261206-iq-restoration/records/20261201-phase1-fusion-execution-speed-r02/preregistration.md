# 训练与正式预测加速验证

代码提交 `d115dc869585d3e31c56153d8b314cd29b9d7253`。环境为 N607 CVS-RFFI、RTX 3090、FP32、关闭 TF32。工作目录为 `n607-project:/releases/20261201-phase1-fusion-execution-speed-r02-release`。不可覆盖输出为 `n607-project:/runs/20261201-phase1-fusion-execution-speed-r02`。命令为 `<host-home>/.conda/envs/CVS-RFFI/bin/python -u n607-project:/runs/20261201-phase1-fusion-execution-speed-r02/benchmark.py lora` 与相应 `wisig`，主任务卡分别为 GPU5、GPU7。WiSig 预测使用 GPU7 对照 GPU7／1／6。每张卡至多一个本 run 工作进程，启动门槛至少 8192 MiB 空闲。

同一合法源种子和数据契约下各跑 40 步常规训练与 CUDA Graph 训练。LoRa 使用 5 个源 RX 的 200 个隐标签 U 包及已授权冻结 E104 同包表征。WiSig 使用 15 个源 RX/日期组的 600 个隐标签 U 包及各两个依法模拟的受扰观察，训练无识别器。比对所有参数，允许 FP32 的绝对误差 2e−6 与相对误差 3e−5，核对同源冻结默认头类别。

LoRa 使用已曝光的历史相位保持正式权重和正式 Pluto-2 的前 256 个物理包，回放 clean 与低城区。WiSig 使用已曝光的历史相位保持正式权重和原有七景各前 2048 个固定物理包。比较归档盲预测逐包类别和执行时间。只读取已曝光的 IQ 与盲预测，零测试真值读取，零目标拟合，零新候选评分。保留原正式数据、权重和结果。真实源 smoke 或参数、类别任一对拍失败即停止受影响分支，保留现场。输出为 fit 和 predict JSON、运行日志、GPU/PID/CWD、归档与提交核验。

r02 为 WiSig 单支恢复。r01 漏带 R17 导入依赖而退出，本次补带 Git 已有的 tools/r17_activation_factorization.py。LoRa 沿用 r01，数据、代码提交、测量范围与停止规则不变。