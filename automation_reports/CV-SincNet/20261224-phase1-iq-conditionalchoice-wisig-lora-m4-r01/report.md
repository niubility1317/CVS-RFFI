# 按基准错误与条件纠回分解的单包选择

[实验矩阵](experiment.json) · [执行记录](events.jsonl) · [同一候选集](../20261224-phase1-iq-packetchoice-wisig-lora-m4-r01/report.md)

单独估计 BTL1 发生错误的概率 p、出错时替代波形纠回的条件概率 g 和原来正确时替代波形误伤的条件概率 h。预计净增益为 p g − (1−p) h。每个选择网络使用源训练折中正确与错误样本各占一半的加权二元交叉熵，推理时按当折实际基准错误率校正先验。错误是指相对于同侧干净包冻结 PAMF 预测发生偏离。每个条件分支只使用其相应状态的样本计算损失。

五个选择网络分别留出一台源接收机，预计增益取五折平均。CSP0 对预计增益为正的包选最高分，其他保留 BTL1。主版本 CSP1 使用源端折外预测校准门槛。若原始 BTL1 在 33,600 条源判断中偏离干净包 m 次，则门槛取每包最大折外预计增益中第 m+1 大与零的较大值，严格超出才替换。按此定义，折外切换次数至多 m 次，部署时沿用该固定数值，不根据测试数据排序或限定比例。另在 300 个独立 U 包上报告判定和纠回率。

使用 SPC 训练前保存的同侧源 U 单包特征、判断一致性和接收机分组。每侧 4,800 包，原 5 个校正器拟合样本及其配对成员已排除。BTL1 与五个校正模块保持冻结。样本、归一化、权重和教师严格分侧，WiSig Main 三视图 2026092701，LoRa E112 2026092702。选择训练不读取源 U 身份、源 V 或目标，不继承 SPC 的选择权重。推理只用当前 IQ，原始、BTL1、CGR7、RPA7、RCF1、FMC1 和 NBD1 候选共享一次恢复主干。五个选择网络共 747,905 个参数，完整网络 10,581,337 个。

每折 3,840 包，8 轮，批量 128，1,680 步末步冻结。AdamW 0.0006 余弦至 0.00002，衰减 0.01，梯度裁剪 1，初始种子 2026122410。预登记开发面板保留七景、单识别器和原物理顺序，WiSig 每景 33,600 包，LoRa 每景 6,000 包。七景预测冻结后独立评分。主方案 CSP1 严格超过两侧 BTL1 的 159,934 和 28,442 次受扰判断，或均达到 85%，才进入论文全量三识别器复测。最终按两侧同一结构全量跨接收机六景平均准确率各达 85% 判断。该基准有历史开发曝光。

提交 `232d9d5986b2867db7079cea0c0ff266c0ef4898`。N607 工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261224-phase1-iq-conditionalchoice-wisig-lora-m4-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261224-phase1-iq-conditionalchoice-wisig-lora-m4-r01`。FP32 关闭 TF32，首步同侧真实权重和缓存比对，无查询。10 个任务、4 行。N607 0 至 7，按剩余显存持续 30 秒派发。每卡本次最多一条 GPU 进程。准备和训练 WiSig 3900 MiB、LoRa 7100 MiB，预测 4400 和 6400 MiB，CPU 评分最多两条。 技术失败、非有限值、输入错误、输出冲突或预测不全即停止新派发。保存完整权重、折记录、阈值、切换次数、预测、独立分组评分及成本。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261224-phase1-iq-conditionalchoice-wisig-lora-m4-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu conditional_choice_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 完成记录

N607 VERIFIED。CSP1 达到全量复测条件。[查看逐版本和留出结果](overview.md)。
