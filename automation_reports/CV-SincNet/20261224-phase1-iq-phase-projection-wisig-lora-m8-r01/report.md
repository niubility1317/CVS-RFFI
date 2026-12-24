# 全局相位变化下的单包波形恢复

[矩阵](experiment.json) · [执行记录](events.jsonl) · [既有全量对照](../20261224-phase1-csp1-full-wisig-lora-m4-r01/overview.md)

检验恢复器是否过于依赖单个包的初始相位。输入的每个复样点乘上相同的单位复数，各相位共用同一个固定恢复器。将每份输出旋转回原始坐标后对复数 IQ 直接求均值。两相使用 0° 和 180°，四相增加 90° 和 270°。两相结果在整体反号后也反号，四相结果在输入整体旋转 90° 之后也旋转 90°。原始时序和相对相位关系不受输入旋转影响。每次仅处理一个物理包，无跨包统计、预测投票或选择模型。

| 版本 | 冻结主干 | 相位数 | 参数 |
|---|---|---:|---:|
| PHC0 | PGT2 | 2 | 559,019 |
| PHC1 | PGT2 | 4 | 559,019 |
| PHC2 | BTL1 | 2 | 8,876,052 |
| PHC3 | BTL1 | 4 | 8,876,052 |

两侧只共用算法。各侧独立加载原 PGT2 或 BTL1。PGT2 来源为本侧 LCF1、C0、PGD0，BTL1 来源为本侧 BTF23 和原源端投影。保留此前的开发面板曝光。首步核对同侧来源、参数、冻结状态、单包与分组结果以及相位变换是否相符。无新增拟合、梯度和权重更新。两相与四相比较复用前两个输出，逐版本单测成本。

源诊断使用同侧 300 个留出 U 包及既有模拟六景。WiSig Main 和 LoRa Full E112 原论文三份识别器各自比较干净判断。检查相位旋转 90°、完成恢复再逆旋转后的变化，计算相对未旋转输出的均方根比例。另按接收机统计一致性、纠回、误伤和波形误差。无 U 身份、源 V、目标数据拟合或其他侧权重。恢复器不读识别器信息。

正式预测使用已曝光单种子 20% 开发面板。WiSig 2026092701，每景 33,600 包。LoRa 2026092702，每景 6,000 包。每行七景固定后独立评分，干净单列。原主干复用已有同包预测。仅预定主版本 PHC3 两侧受扰六景同时严格超过 BTL1 的 159,934 和 28,442 次正确，或两侧均达 85%，才进入全量三识别器复测。最终按论文全量跨接收机受扰六景三种子平均分别达到 85% 验收。

提交 `cbece0a107ca83ee7eed9312fa7cb8da850fb166`。N607 工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261224-phase1-iq-phase-projection-wisig-lora-m8-r01-release`，输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261224-phase1-iq-phase-projection-wisig-lora-m8-r01`。FP32，关闭 TF32。18 个任务、8 行。N607 物理 0 至 7 按剩余显存持续 30 秒派发，本任务每卡最多一条 GPU 进程。WiSig 至少 4900 MiB，LoRa 至少 7700 MiB，独立 CPU 评分最多两条。前一轮 RXT 只余最后一个预测进程与 CPU 评分，在预测结束前排除其已分配的物理卡。 输入错误、非有限值、输出冲突、技术失败或预测缺项则停止新派发。保留独立部署状态、分接收机诊断、七景预测、评分及成本。

~~~sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261224-phase1-iq-phase-projection-wisig-lora-m8-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu phase_projection_run.py > controller.log 2>&1 < /dev/null & echo $!
~~~

## 完成记录

N607 VERIFIED。PHC3 未达到全量复测条件。[逐版本和分组结果](overview.md)。
