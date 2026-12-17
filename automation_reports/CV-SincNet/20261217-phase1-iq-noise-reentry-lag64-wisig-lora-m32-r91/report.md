# 频带减噪与二次恢复的双侧冻结干预

[逐行配置、来源与命令](experiment.json) · [运行事件](events.jsonl)

## 预登记问题

在完全相同的受扰包上，检验已具备的噪声估计能力是否可以提高真实接收机上的发射机识别率。采用同侧 r89 的完整逐点普通和差分两套状态，原始 E50 与 E112 PAMF 各自冻结。以逐点差分直接恢复 SFD11 为原参照 G，普通逐点头 SFD5 的五折噪声均值还原至接收能量尺度，作为基础估计。两套共同基座权重必须相同。只保留必要的逐点输出模块。总计 17,538,164 参数，新增更新 0。

| 版本 | 处理与规则 | 共享组 |
| --- | ---: | ---: |
| NRE0 | 全频，二次恢复 | NRE0 |
| NRE1 | 全频，四分之一步 | NRE0 |
| NRE2 | 全频，坐标搬移 | NRE0 |
| NRE3 | 全频，局部方向一致 | NRE0 |
| NRE4 | 估计带内，二次恢复 | NRE4 |
| NRE5 | 估计带内，四分之一步 | NRE4 |
| NRE6 | 估计带内，坐标搬移 | NRE4 |
| NRE7 | 估计带内，局部方向一致 | NRE4 |
| NRE8 | 估计带外，二次恢复 | NRE8 |
| NRE9 | 估计带外，四分之一步 | NRE8 |
| NRE10 | 估计带外，坐标搬移 | NRE8 |
| NRE11 | 估计带外，局部方向一致 | NRE8 |
| NRE12 | 双头一致性，二次恢复 | NRE12 |
| NRE13 | 双头一致性，四分之一步 | NRE12 |
| NRE14 | 双头一致性，坐标搬移 | NRE12 |
| NRE15 | 双头一致性，局部方向一致 | NRE12 |

频带掩码从受扰包减去估计噪声后的复频谱中取累计 99% 能量的最少频点，带内外互补。双头一致性以两套五折估计的均值复互谱实部乘 2，除以两者各折平均功率之和，截取至 0 到 1，作用于普通估计。无测试端标识符、跨包统计、干净参考、额外 PAMF 或精确噪声参与恢复。

令 y 为输入，z=G(y)，n 为选定估计，q=G(y−n)。四条输出依次为 q、z+0.25(q−z)、z−T(n)、z+w(q−z)。T 在原位与前移 24 点两种坐标中拟合复增益，在无漂移和间隔 64 点的互相位斜率之间按 y 至 z 拟合误差选择，将同一变换用于 n。w 是 q−z 与 −T(n) 在 64 点块内的非负归一化内积，兼顾方向和幅度，线性插值到逐点。单独执行坐标搬移时只调用一次 G。

## 诊断与判定

每侧 300 个预留源 U 包，在六个场景中与同包原始干净 PAMF 判断比较。带内和带外分别执行预测带与实际带、估计噪声与实际噪声的四种交叉干预；全频和一致性固定处理方式再替换实际噪声。额外信息严格限于预留源包的机制分析。源统计独立记录修复量、误伤、残留能量、估计支持与真实支持的交并比。

WiSig 每景 33,600 个实测物理包，LoRa 每景 6,000 个实测物理包，六种受扰环境由模拟器叠加，同一个包重复用于七景。六景正确数分别除以 201,600 和 36,000，两侧准确率各占一半。干净包单独计分。以下准确率单位为 %，差值单位为百分点。相对每个指定对照，要求两侧受扰六景都提高且各自干净下降至多 0.25 个百分点。表中“是”只表示本次点估计达到这条预设规则。面板已用于开发，单训练种子。

正式测试每侧 16 行，七景完整预测后独立评分。逐一与 TC1、PR5、CFX5、BIP2、BIP12、SFD4、SFD5、SFD11 及本批其他规则同包比较，合计每侧 248 组。主要检查相对 SFD11 的双侧六景、干净保持、低城和低郊。优先考虑双侧均提升且低城未下降的方案。以接收机整簇重采样 20,000 次。全部结果保留，不按目标重排或调整。

## 执行

提交 4d5549deacba0d31684f7e41c46a132d38fbe86c。工作目录 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-noise-reentry-lag64-wisig-lora-m32-r91-release`，环境 `/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off`。运行根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261217-phase1-iq-noise-reentry-lag64-wisig-lora-m32-r91`，独立评分根 `/home/szu2070436088/2510044040/CV-SincNet/runs/20261217-phase1-iq-noise-reentry-lag64-wisig-lora-m32-r91-scores`。N607 卡 0 至 7，每卡最多一条本任务 GPU 进程，启动时剩余显存至少 7,800 MiB，计入其他任务最多两条 Python 计算进程。真实权重无查询检查后自动组装、测试及独立评分。技术失败、输出冲突或错误合同停止新派发，保留健康工作和原产物。产物包含冻结组合、源干预、预测、改动统计、分层计数和日志。

首次合成相位检查发现分段平均对幅度包络敏感。正式执行前改用间隔固定的逐点互相位并保留零漂移对照，原误差标准不变，修订后 5 项定向检查通过。首次检查版本没有创建正式运行根。

调度命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-noise-reentry-lag64-wisig-lora-m32-r91-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py noise_reentry > controller.log 2>&1 < /dev/null &`，独立评分命令 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261217-phase1-iq-noise-reentry-lag64-wisig-lora-m32-r91-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu score_motion_field.py noise_reentry > independent.log 2>&1 < /dev/null &`。
