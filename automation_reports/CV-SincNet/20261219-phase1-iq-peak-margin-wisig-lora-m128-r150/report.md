# R150　参考峰贡献、模拟器监督秩八融合与困难重放

[矩阵](experiment.json) · [事件](events.jsonl) · [R149](../20261219-phase1-iq-local-fusion-wisig-lora-m128-r149/overview.md)

## 比较与约束

主方案 CPK63，次方案 CPK57、CPK59。对照为同侧对应种子的 PDV4、RFD25、LCF1 和 LCF59。两侧相对于 PDV4 受扰六景均需严格提高，干净各自损失不超过 0.25 个百分点。附报各 TX、RX 净纠回、剔除贡献最大设备的剩余收益、仅合成正确和困难场景。两侧按各自受扰总数汇总后等权，按接收机整组配对重采样 20,000 次。已曝光面板，全部行均执行，测试结果不参与任何训练、选模或调参。

同侧 R128 PDV0 第 2,400 步权重按 PDV4 规则固定。沿用 R148 同侧 8 个分片中前四组做生成训练，第五组做独立增益拟合，第六组不使用。合计每侧 6,000 个源 U 物理包，跨组剔除共用伙伴；独立 300 个留出包仅做机制诊断。两侧不互用样本、统计、恢复器权重或识别器。WiSig Main 三视图 E50 和 LoRa Full 原六段 E112 分别冻结，源 U 的 TX 隐藏，无 V 或目标拟合。部署恢复器只用单包 IQ，模拟器信息、额外观测、识别器内部量和干净参考均不进入恢复推理。

## 生成组与读出

组 0 用新种子复现上轮固定半量联合训练。8 加入按干净伪类及基底最强竞争类分组的分类间隔偏移约束。16 再以 P(s) 对干净伪类的支持度调节可信度，s 是模拟器加噪前的同信道观测，P 是冻结基底。24 在 16 上对所有样本保护原生响应峰。32 在 16 上改为逐段用基底响应替换恢复后的响应，依据伪类间隔的变化决定鼓励或抑制已发生的峰切换。WiSig 用原生相关时延峰，LoRa 用逐段解啁啾频谱峰。40 在 32 上再保护单路最佳间隔。48 和 56 从同配方训练至 2,400 步后均再训练 600 步，对比均匀和低郊、低城优先的新噪声重放。比较 8 对 0、16 对 8、24 对 16、32 对 16 和 24、40 对 32、48 对 40、56 对 40 和 48。

生成器每组 4,800 包，每包 18 条信道各两份噪声，六景受扰数为 19,200、19,200、38,400、19,200、19,200、57,600，每步 36 对和 2 个干净控制。追加训练使用其中 1,200 个包，分别增加 43,200 个受扰输入和 1,200 个干净控制，均匀每包六景追加 4、4、8、4、4、12 份，困难组为 2、2、12、2、2、16 份。相同信道重访使用不同噪声。AdamW 0.0002 余弦至 0.00001，重放另起 0.00004 至 0.000005，保留优化器状态。

A 频域、B 时域、C 全量和、D 半量和、E 时域半量、F 时域四分之一、G 秩八局部双路增益、H 同结构加精确监督。G 和 H 从相同初值、同批源 U 训练，独立优化器各 600 步，AdamW 0.001 至 0.00005。对比 H 对 G 和 D、G 对 D、D 对 C、B 对 A、E 对 B、F 对 E。16 个时间窗，八维隐变量额外监督实际噪声能量比、信道和噪声所需修正能量、复相关及两路实际修正方向。独立拟合 1,200 个物理包，共 44,400 条。模型种子 2026124301、缓存重绘起点 2026124111、增益拟合顺序 2026124308。

固定 20% 接收机面板，WiSig 每景 33,600 包、LoRa 每景 6,000 包，每行干净与六景预测固定后独立评分。每侧 64 个输出、712 个历史参照，每侧 47,584 组配对。

## 发布

代码 60096c44a79b1f9744ed6694d7ad34f581e8714d。N607 GPU 0 至 7 按当前容量自动分配，至少空闲 6,144 MiB 且原有 Python 计算进程少于两个，每卡本任务最多一个 GPU 进程。真实权重无查询检查通过后转入训练、预测、独立评分。技术失败、非有限、数据契约冲突、输出碰撞时停止新派发，保留其他健康任务。保存训练历史、权重、动作统计、七景预测、逐行评分和分组报告。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-peak-margin-wisig-lora-m128-r150-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-peak-margin-wisig-lora-m128-r150`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-peak-margin-wisig-lora-m128-r150-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-peak-margin-wisig-lora-m128-r150-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py peak_margin > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-peak-margin-wisig-lora-m128-r150-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py peak_margin > independent.log 2>&1 < /dev/null &`。
