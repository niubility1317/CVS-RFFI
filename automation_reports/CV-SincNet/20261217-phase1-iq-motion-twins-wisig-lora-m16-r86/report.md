# 同信道换噪声收益差与复残差特征

[配置、来源、逐行冻结条件](experiment.json) · [事件](events.jsonl)

## 预登记

训练依据为 r85 源域中不同噪声下同一候选的收益发生变化。对同一侧、同一 TC1、完全相同的 20,000 个原始输入与 12 条时延干预，比较有无同信道收益差监督和有无复频谱残差输入。所有物理包与分组在目标访问前确定，固定相同随机种子和训练步骤。

| 版本 | 输入和损失 |
| --- | ---: |
| MTW0 | 时域特征，整包时移 |
| MTW1 | 时域特征，开放时变 |
| MTW2 | 时域特征与噪声差分，整包时移 |
| MTW3 | 时域特征与噪声差分，开放时变 |
| MTW4 | 时域与复频谱残差，整包时移 |
| MTW5 | 时域与复频谱残差，开放时变 |
| MTW6 | 时域、复频谱残差与噪声差分，整包时移 |
| MTW7 | 时域、复频谱残差与噪声差分，开放时变 |

WiSig Main 三视图 E50 与 LoRa 六段 E112 各自独立冻结。分别核对 r78 源波形缓存和 r85 真实 PAMF 干预记录，按物理包、接收机、场景和重放编号对应。每侧 200 个 L、600 个 U，不读发射机标签、V 或目标。每包干净一份、常规 12 份、困难附加 6 份、同信道换噪声 6 份。全部 5 折留一源接收机校准，每个批次由两个不同接收机组成，含 24 对匹配观测和 52 个其他输入，全部版本完整遍历 6 轮、1,200 步。

每个网络在 16 个时间区间读取 26 个时域特征。增强组在相位对齐后增加 16 个频点的锚点功率、创新功率及复互谱实部与虚部。模型总参数分别为 7,894,971 和 7,915,451，训练头为 302,175 和 322,655。基础目标为 0.2 倍波形收益与 0.8 倍冻结 PAMF 收益的组合，另加 0.02 倍精确分段噪声与残差监督。差分组对配对收益之差增加 0.5 倍均方误差及 0.05 倍按幅值加权的方向损失。推理只输入当前包 IQ，无成对输入、干净参考、模拟器参数或 PAMF 特征。

在同侧 TC1 最后一步建立亚采样校正。候选含正负 0.125、0.5、1.5 点整包时移，正反两个方向的 0.5、1.5 点线性斜坡和 0.75 点二次曲线。三次插值只在采样支持内使用，边界不足时保持原值。每对版本共享同一份训练状态，偶数只允许整包时移，奇数同时开放时变方案。

WiSig 每景 33,600 个实测物理包，LoRa 每景 6,000 个实测物理包，六种受扰环境由模拟器叠加，同一个包重复用于七景。六景正确数分别除以 201,600 和 36,000，两侧准确率各占一半。干净包单独计分。以下准确率单位为 %，差值单位为百分点。相对每个指定对照，要求两侧受扰六景都提高且各自干净下降至多 0.25 个百分点。表中“是”只表示本次点估计达到这条预设规则。面板已用于开发，单训练种子。

双侧分别比较 TC1、PR5、首组 CFX5、MTF4 至 MTF7 与本矩阵所有配对，每侧 84 组。固定七景完整预测后独立评分，按原接收机整簇重采样 20,000 次。优先检查两侧同时优于 TC1、PR5 及 CFX5，干净每侧各下降至多 0.25 个百分点。已暴露开发面板，不以结果调整本批矩阵。

## 执行条件

提交 003a217b1acec699b6ede7a8bdd1c3ecdcfdf110。工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-motion-twins-wisig-lora-m16-r86-release`，环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`。唯一输出 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261217-phase1-iq-motion-twins-wisig-lora-m16-r86`、独立评分 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261217-phase1-iq-motion-twins-wisig-lora-m16-r86-scores`。所有验证、训练、预测与评分在 N607。卡 0 至 7，起动前剩余至少 7,800 MiB，本轮每卡一条，计入其他 Python 进程后至多两条。真实同侧权重检查通过后自动训练测试，出现技术失败、异常数值或合同错误即停止新增派发，保留健康工作。目录保留状态、日志、末步、覆盖、七景预测、动作统计和独立分数。

调度命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-motion-twins-wisig-lora-m16-r86-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py motion_twins > controller.log 2>&1 < /dev/null &`。独立评分命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-motion-twins-wisig-lora-m16-r86-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py motion_twins > independent.log 2>&1 < /dev/null &`。
