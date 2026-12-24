# CSP1 双数据集全量复测

[矩阵](experiment.json) · [执行记录](events.jsonl) · [开发门槛与结果](../20261224-phase1-iq-conditionalchoice-wisig-lora-m4-r01/overview.md)

开发面板预指定 CSP1 相对 BTL1 在 WiSig、LoRa 受扰六景分别净增 27 和 10 次正确，满足双侧严格提升条件。两侧按接收机重采样区间均覆盖零。保留原权重、原门槛和原读出，单包 IQ 推理。相同架构，不共享样本、统计量、权重或识别器。训练与来源详见开发矩阵。

全量复测仅新预测 CSP1。WiSig 按原论文 residual/post_sync/noeq，跨接收机每景 126,000 包，跨接收机且跨日期每景 42,000 包单列。LoRa Full 每景 30,000 包。干净与六种 practical 分别预测，固定三份 PAMF，种子 2026092701、02、03。每侧全七景、三种子完成后，在无真值进程合并，按相同物理顺序取 [MGC7 全量对照](../20261224-phase1-mgc7-full-wisig-lora-m4-r01/overview.md)的第二列 BTL1。独立 CPU 评分进程核对原稿 PGT2、原始顺序和三识别器，再连接真值。不得依据结果切换策略或选择性重跑。

验收目标为 WiSig 和 LoRa 跨接收机六景合并准确率的三种子均值分别至少 85%。另列 Macro-F1、逐种子和逐景、分接收机和发射机、WiSig 日期、纠回与误伤、相对 PGT2 和 BTL1 的净变化和按接收机重采样 2,000 次的区间。开发面板有历史曝光，统计解释限当前基准。

提交 `0c4b7042bce33bdde02811b6b633eed863c1bc18`。N607 工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261224-phase1-csp1-full-wisig-lora-m4-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261224-phase1-csp1-full-wisig-lora-m4-r01`，FP32，关闭 TF32。每侧先执行真实权重无查询检查。每侧 7 个互斥场景任务、1 次合并和 1 次独立评分。共 20 个任务，两侧共 4 行读出，BTL1 为复用。N607 物理 0 至 7，每卡本任务最多一个进程，WiSig 要求持续 30 秒有 4400 MiB 余量，LoRa 7100 MiB。CPU 合并或评分最多两条。 输入错误、技术故障、非有限值、输出冲突或预测不全即停止新派发，保留已有产物。保存预测、单包时延、逐场景、配对及分组表。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261224-phase1-csp1-full-wisig-lora-m4-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu csp_full.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 完成记录

N607 VERIFIED。双侧 85% 目标仍未达成。CSP1 的六景准确率在 WiSig 和 LoRa 分别为 80.0343% 和 78.1861%。两侧均高于 PGT2，均低于 BTL1。见[全量分析](overview.md)。
