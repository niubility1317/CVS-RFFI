# PNF 原生接收域前置降噪

[矩阵](experiment.json) · [运行记录](events.jsonl) · [源域载波核查](../20261224-phase1-iq-cyclefield-wisig-lora-m16-r01/source_alignment.md)

## 动机与方法

LoRa 源侧整包对齐对载波斜率极敏感。之前的源 U 诊断中，原始 LoRa 接收信号与干净识别器一致 1,278/1,800，按模拟器提供的真实噪声移除后为 1,614/1,800。因此单独检验以无新增噪声的同次接收波形为目标，能否保留信道相位并提高身份恢复。精确减噪只用作源端诊断。

每个包的 1、2 个周期前后邻域以 17 点滑动窗口拟合复数响应，拼接相邻样点和对齐波形，在当前相位坐标上用六个时域和跨周期卷积块估计噪声及尺度。当前观测减去估计噪声后送进冻结的 BTL1。两侧使用相同架构，独立训练，WiSig 与 LoRa 的周期按原定义分别为 20 和 1,024 点。单侧新增 292,524 个参数，完整模型 9,168,576 个。

## 输入与控制

复用 [R148](../20261219-phase1-iq-direct-paired-wisig-lora-m128-r148/report.md) 的 4,800 个同侧 U 包，按原始物理顺序和 18 条信道抽样，每侧 86,400 份无新增噪声的接收信号。用原有两份合成加噪数据与同信道无噪声值的差估计每条信号的噪声功率，每轮独立重抽两个复高斯实现。仅同包、同信道比较；保留低仰角较多的原始源抽样。U 真值、源 V 和目标不进入拟合。原同侧 BTL1 和识别器来源见[主体记录](../20261222-phase1-btf23-factor-wisig-lora-m48-r01/report.md)与登记，不读取前两轮学生权重。历史开发面板已曝光。

训练两轮共 7,200 步，每步 24 对加噪包和四个未改动包，按剩余误差、两噪声输出一致性、干净保护和噪声尺度拟合。AdamW，学习率 0.0005 余弦降至 0.00001，权重衰减 0.001，梯度裁剪 1。初始化和排列种子 2026122402，噪声种子 2026122403。F 和 BTL1 均无梯度更新，前端拟合无识别器输出。冻结后 300 个源 U 留出包分别比较原受扰、预测去噪、模拟器精确去噪通过同一 BTL1 后与原包 PAMF 判断的一致数，并测输入波形相对真实无噪声接收信号的误差。该信号不进入正式推理。

## 评估与运行

PNF1 按完整强度部署，PNF0 按 0.5 作对照，权重相同。WiSig Main Full 每景 33,600，LoRa Full 每景 6,000，均为原固定 20% 面板。各版本完整七景固定后独立评分。主版本双侧同时超过 BTL1（159,934 和 28,442）或双侧达到 85% 才按原论文全量三份冻结识别器复测。目标保持同一结构分别在 WiSig residual 与 LoRa Full 跨接收机六景的三种子准确率均值达到 85%，另列干净和 WiSig 跨日期表现。

Git `0c4d1561ea16c574a4b8b3253b4da32c629b580e`。N607 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261224-phase1-iq-pairedfront-wisig-lora-m4-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261224-phase1-iq-pairedfront-wisig-lora-m4-r01`。FP32，关闭 TF32。10 项任务、4 行。首步用真实 BTL1 和源波形作无查询冒烟。N607 0 至 7 按剩余显存持续 30 秒派发。每卡本次最多一条 GPU 进程。准备和训练 WiSig 3900 MiB、LoRa 7000 MiB，预测 4400 和 6400 MiB，CPU 评分最多两条。 技术失败、输入不符、输出冲突、非有限或预测不全时停止新派发，保留已有任务和产物。逐行保存配置、权重、训练历史、留出诊断、时延、预测及配对结果。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261224-phase1-iq-pairedfront-wisig-lora-m4-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu paired_front_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 完成记录

N607 VERIFIED。PNF1 未达到全量复测条件。[查看逐版本和留出结果](overview.md)。
