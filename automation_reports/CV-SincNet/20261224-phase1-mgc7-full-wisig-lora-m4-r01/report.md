# 统一恢复器的全量三识别器复测

[矩阵和输入](experiment.json) · [状态](events.jsonl) · [开发试验](../20261224-phase1-iq-margin-wisig-lora-m16-r01/overview.md)

预指定大容量 MGC7 通过开发面板双侧门槛。复用其同侧冻结权重和嵌入的 BTL1，另核验原始 BTL1。PGT2 取原稿全量 20261223-phase1-pgt2-paper-wisig-lora-m20-r01 的 main 输出。各数据集使用同一网络、独立权重，恢复器在测试时只看当前包。WiSig 主表 cross_rx 每景 126,000 包，cross_both 42,000 包单列，均为 residual/post_sync/noeq。LoRa Full 每景 30,000 包。按原顺序匹配固定三份 PAMF，种子 2026092701、02、03。来源及版本选择沿用开发记录。开发基准已曝光，跨种子统计描述识别器变化。

不训练。逐侧三份识别器、两个读出和七景全冻结后，另进程验证既有 PGT2 全量列、原始记录次序和三份识别器身份，随后连接真值。先比较两侧各自 cross_rx 受扰六景的三种子平均准确率是否均严格超过 PGT2，再单列对 BTL1 的差值。每景类别宏平均 F1 再跨六景平均。置信区间按接收机整体重采样 2,000 次。干净、逐景、逐接收机、TX、WiSig 日期、纠回与误伤分别报告。

提交 `d6fe590b643ba920f6493d81b19289047be24717`。N607 工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261224-phase1-mgc7-full-wisig-lora-m4-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261224-phase1-mgc7-full-wisig-lora-m4-r01`。FP32，关闭 TF32。首步真实权重无查询检查，随后自动预测及独立评分。One new process/card, 30s sustained free MiB WiSig/LoRa 3200/4200 for source checks and 4400/6400 for prediction, two CPU score slots. 输入或技术错误、碰撞、非有限值、预测或评分缺项时停止新派发，保留现有输出。产物含无查询记录、耗时、预测、逐种子结果、分组及重采样表。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261224-phase1-mgc7-full-wisig-lora-m4-r01-release || exit 1; SUBBAND_ARM=MGC7 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu band_full.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 完成记录

N607 VERIFIED。PGT2 对照下两侧都提升。BTL1 对照下未取得双侧严格提升。见[全量分析](overview.md)。
