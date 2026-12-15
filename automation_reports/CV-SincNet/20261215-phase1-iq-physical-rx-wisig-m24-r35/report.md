# WiSig 物理接收机分组下重新训练 24 行

[矩阵和预算](experiment.json) · [事件记录](events.jsonl) · [只修正标签的对照](../20261215-phase1-iq-aligned-joint-wisig-m6-r34/report.md) · [跨方向对照](../20261215-phase1-iq-path-n5-wisig-lora-m16-r31/roadmap.md)

## 从实际物理包开始

读取 F0 实际 IQ 存储旁的物理 ID 索引，按 ID 将元数据对齐到存储行。仅使用 WiSig 的 6,300 个有标签包和 56,700 个无标签包，各接收机从 U 留出 60 个，其他 56,400 个 U 参与训练。对 62,700 个训练包逐对检查同一物理接收机、同一角色、互为配对且排除自身。无标签真实发射机身份保持隐藏。

每包六景各两次模拟，原生复 IQ 256 点，25 MHz，后同步，无新均衡。每份受扰波形、无新增噪声参考和精确轨迹来自同一次模拟调用。每侧干净参考、接收机分组及统计均在新目录独立计算。训练数据和旧留出集合可能不同，不加载旧恢复器权重、优化器或中间缓存。只使用原本就按物理 ID 读取源数据的 WiSig 三视图 PAMF E50（2026092701），保持原默认头。

## 对照

RX3 和 RX4 都从零开始训练 6,000 步，种子 2026121511，分别开启与关闭冻结 PAMF 指导。Q、Z 各自从新 RX3 分叉。六组 JT 只从新 Z0 的 N5 权重分叉。同一次评估使用原固定测试子集和原标签映射。

| 版本 | 改动 | 起点 | 本阶段更新 |
| --- | ---: | ---: | ---: |
| RX3 | 从头训练，冻结 PAMF 指导 | 随机 | 6000 |
| RX4 | 从头训练，关闭 PAMF 指导 | 随机 | 6000 |
| Q0 | 缓存教师的 U3 对照 | 新 RX3 | 6268 |
| Q1 | 同包双视图特征一致性 | 新 RX3 | 6268 |
| Q2 | 四点重排局部卷积 | 新 RX3 | 6268 |
| Q3 | 重排与双视图一致性 | 新 RX3 | 6268 |
| Q4 | U3 无标签三次访问 | 新 RX3 | 4700 |
| Q5 | 重排与双视图一致性，三次访问 | 新 RX3 | 4700 |
| Q6 | 同宽 U3 长训 | 新 RX3 | 12536 |
| Q7 | 双视图一致性与低干扰保护 | 新 RX3 | 6268 |
| Z0 | 原 N5，干净教师缓存 | 新 RX3 | 12536 |
| Z1 | N5 加复频谱超额误差 | 新 RX3 | 12536 |
| Z2 | 新增路径滤波，不加物理标签 | 新 RX3 | 12536 |
| Z3 | 同结构，仅功率监督 | 新 RX3 | 12536 |
| Z4 | 同结构，完整 16 项监督 | 新 RX3 | 12536 |
| Z5 | 完整监督加频谱误差 | 新 RX3 | 12536 |
| Z6 | 扩宽网络和完整监督 | 新 RX3 | 12536 |
| Z7 | 扩宽网络、完整监督加频谱误差 | 新 RX3 | 12536 |
| JT0 | 原始受扰输入微调本侧 PAMF | 新 Z0 | 1568 |
| JT1 | 冻结 PAMF，只更新 N5 | 新 Z0 | 1568 |
| JT2 | 冻结 N5，只更新 PAMF | 新 Z0 | 1568 |
| JT3 | 两网联合，加干净参考保持 | 新 Z0 | 1568 |
| JT4 | 两网联合，关闭额外干净参考保持 | 新 Z0 | 1568 |
| JT5 | 两网同时更新，切断新 PAMF 到 N5 的梯度 | 新 Z0 | 1568 |

Q 和 Z 的批量均为 96，融合 AdamW，主干 0.000065，新增层 0.00032，余弦至 0.000003，分组种子 2026121561。基础期 AdamW 0.00032，余弦至 0.000008。联合组种子 2026121574，恢复器与 PAMF 分别为 0.000012 和 0.000002，余弦至 0.0000001。权重衰减均为 0.0005。FP32，关闭 TF32。只有 JT 组使用 L 身份，U 的伪标签来自同侧冻结的原始教师。

[Q 组详情](../20261215-phase1-iq-efficient-wisig-lora-m16-r29/report.md) · [Z 组详情](../20261215-phase1-iq-path-n5-wisig-lora-m16-r31/report.md) · [JT 组详情](../20261215-phase1-iq-n5-joint-pamf-wisig-lora-m12-r32/report.md)。沿用各组对照、预算与原先评价条件。固定最终步，七个视图各 33,600 包全部预测完成后独立评分。综合新 WiSig 与原 LoRa 同方法时，两侧六景均有正收益、各侧干净包较对照损失不超过 0.25 个百分点才记共同改善。测试不回流训练或替换权重。

## 执行

执行提交 f49db014071ab13405c4fa18fb7ea2f8011ba2ea，目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-physical-rx-wisig-m24-r35-release，输出 /home/szu2070436088/2510044040/CV-SincNet/runs/20261215-phase1-iq-physical-rx-wisig-m24-r35，日志在 logs。先用 10 个 CPU 进程生成训练包和模拟标签。N607 GPU 0、2、3、4、5、7，每卡本队列一条，计入其他 Python 工作最多两条，实际空闲至少 6,300 MiB。先执行真实权重无查询检查。技术错误、数据不匹配、非有限或产物缺失时停止新派发，保留健康工作。

服务器执行 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261215-phase1-iq-physical-rx-wisig-m24-r35-release; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu dispatch.py rx_bound > controller.log 2>&1 < /dev/null &`。

本机回收执行 `C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 -B -u E:/codex/home/worktrees/iq-joint-20261214/CVS-RFFI-repo/experiments/iq_joint/collect.py rx_bound`。
