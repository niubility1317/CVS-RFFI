# 原包保留、相干细节回填与接收机扰动

[矩阵与命令](experiment.json) · [状态](events.jsonl) · [前序参考诊断](../20261219-phase1-iq-reference-trust-wisig-lora-m32-r136/overview.md)

主方案 RWR14 与同种子 PDV4 比较。两侧六个受扰场景准确率都提高，每侧干净准确率下降至多 0.25 个百分点才算点估计达标。报告按接收机整簇重采样 20,000 次的配对区间。评分后分开考察原包独对、PDV4 独对、双方都对或都错，以及干净判错且六景均复现原错误的物理包。跟踪低城、低郊、逐接收机与误伤。预留源包检验不同噪声下的选择质量。

## 信息边界与配对

采用本侧 r128 的 PDV0 第 2,400 步检查点和固定的 PDV4 读出。WiSig Main 三视图 E50、LoRa Full 六段 E112 的 PAMF 参数、缓冲和默认头全部冻结。训练按 R135 的物理索引与噪声顺序重新生成，不载入后续修正器。每侧 1,200 个合法源 U 包，每包 18 个信道，各叠加两次独立噪声，另有干净对照。单轮原始六景 4,800、4,800、9,600、4,800、4,800、14,400 条。两侧样本、教师、参数独立。源 U 无真值，模拟器只在训练中提供同信道配对、无噪声信号、分段噪信比和两次噪声间的恢复效果差异。推理仅输入当前受扰 IQ。

## 机制和消融

保留冻结 PDV4 和字面原包。另用当前包比较零位与提前 24 点两条复数校准路径，取相干度更高者，按相干度平方根调节差分。加入半量回填、时域和频域各两条互补回填。各域按 16 段相对差分能量与包均值的比例分配，幅度由输入决定。五折响应网络同时学习逐候选纠回与误伤、间隔、联合特征、成对噪声差异和分段噪声，单头排除一台源接收机。

- RWR0 至 3 只用自然源输入和原干净参考。
- RWR4 至 7 轮换自然与合成接收机响应，干净参考固定为原波形。
- RWR8 至 11 使用相同轮换，受扰与干净波形都经过对应响应。
- RWR12 至 15 对模拟响应要求原干净参考与对应响应参考同时支持纠回，丢失任一原有支持就计误伤。连续收益取两者较小值。

合成响应按源物理包确定相位，对延后一拍、提前两拍和共轭泄漏分别加 0.06、0.04 和 0.025 的复系数。每个包的同一信道两份噪声与无噪信号共用该响应。每轮每包 9 个信道应用扰动，每条观测在 16 轮中各有 8 轮应用扰动。该设计用于检验人工接收机变化，未借助测试接收机拟合。

每组四种输出依次仅允许原包、仅允许五种回填、全部候选、全部候选且要求每个折都支持。均减去四分之一误伤成本及一倍折间标准差，预期收益为正且可纠回机会高于全误伤风险才修改。共 2,400 步，批量 296，每批 144 对加 8 个干净观测，种子 2026123251。AdamW 学习率从 0.0005 余弦降至 0.00001，折内梯度范数裁剪至 1。

## 测试与发布

固定已曝光的 20% 真实接收机面板，每景 WiSig 33,600、LoRa 6,000 个物理包。干净与六景模拟干扰，各组冻结后全视图预测固定，再由独立评分进程读取真值。每侧 194 个历史参照、16 条新输出，3,224 对同包比较。结果仅作开发诊断，禁止以测试结果回流拟合或选择性重跑。

代码 04c486db4fc0afea9fb4861d7c4ed0adab2760e1，N607 GPU 0 至 7，每卡一条本任务 GPU 进程，剩余至少 6,144 MiB，已有 Python 计算进程少于两个。实际权重无查询检查通过后自动测量、训练、冻结、预测、评分。遇来源不符、非有限数、产物冲突或技术失败停止新派发，保留已有产物和其他健康任务。保存分片、覆盖、检查点、预测、动作统计、分组统计与配对比较。

环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`，工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-raw-return-wisig-lora-m32-r137-release`，运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-raw-return-wisig-lora-m32-r137`，评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261219-phase1-iq-raw-return-wisig-lora-m32-r137-scores`。

命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-raw-return-wisig-lora-m32-r137-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py raw_return > controller.log 2>&1 < /dev/null &  / N607 CPU cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261219-phase1-iq-raw-return-wisig-lora-m32-r137-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py raw_return > independent.log 2>&1 < /dev/null &`。
