# LCD6 共享前端蒸馏预登记

[矩阵、环境与命令](experiment.json) · [状态](events.jsonl) · [固定 LCD6 基线](../20261221-phase1-pdv4-lcf1-decision-distill-wisig-lora-m26-r01/overview.md)

## 研究问题和判定

用户指定上轮已曝光对照 LCD6 为本轮基底。分别检验 TC1 先验、八路频谱和四路时域编辑器是否可以压成一个共享主干。以 SFX4 为主行，要求完整恢复器相对 LCD6 参数减少至少 40%，同版 WiSig 和 LoRa 的受扰六景准确率分别严格提高，干净各下降不超过 0.25 个百分点。独立报告同卡单包时延与身份得失。所有输出预先固定，主行不随分数改变。

保留 O7 和 CP3 物理特征、投影和 TC1 原始决策，用同一学生近似另两路对齐修正。学生联合学习两组编辑器最终贡献，辅以 12 条独立波形及对应隐藏表征、TC1 频谱描述量。SFX0 为波形监督，SFX1 加全套分支与中间监督，SFX2 复用 SFX1 学生并保留原 TC1，SFX3 只用其 TC1 部分并保留原编辑器。SFX4 加入同侧冻结 PAMF 的干净伪类别间隔和已有判断保护，SFX5 用其共享编辑器并保留原 TC1。部署裁去辅助预测头，保留原有对齐、后端风险决策和半宽修正，采用同包独立方向投影合并实现。

## 数据与训练

原始 LCD6 权重已核对同侧身份、实际结构与源端祖先，保留原 R128、R149 和压缩记录。WiSig Main 与 LoRa Full 按各自的同侧原生 IQ、校准参数、权重和识别器隔离执行，PAMF 分别为三视图 E50 和六段 E112。只取 R148 原始合法源 U 配对中第 1 轮 8 个分片各 150 包。每包各景取一条固定信道的两份噪声及一次干净控制，共 1,200 包、7,200 对噪声、15,600 条观测。原留出 300 个 U 包每侧仅作诊断。无 U 发射机真值、源 V、目标拟合或跨侧数据。

每侧三次独立训练，初始化与学习顺序种子均为 2026122166，批量 12 对噪声加 2 条干净，4 轮共 2,400 步，AdamW 0.0005 余弦至 0.000015，权重衰减 0.001，全局裁剪 1。末步冻结后独立加载。沿用已曝光的 20% 面板，WiSig 每景 33,600，LoRa 每景 6,000，同一物理包的干净及六类 practical 先全部固定预测，再独立 CPU 按原顺序评分。按接收机重采样 20,000 次，六景按侧汇总再等权。另测本侧原 LCD6、仅合并反向投影和本行学生，每版同进程交错预热 4 次，正式计时 32 次。不同显卡的绝对时长不交叉计算加速。性能不触发重训或调参。

## 启动与停止

代码 0e4a6a1f79718ec63bba6d31221db5cfe8313aa8。N607 发布目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261221-phase1-lcd6-shared-front-wisig-lora-m12-r01-release，运行根 /home/szu2070436088/2510044040/CV-SincNet/runs/20261221-phase1-lcd6-shared-front-wisig-lora-m12-r01，日志位于运行根 logs。GPU 0 至 7 动态分配，空闲显存至少 8,000 MiB 且原有 Python 计算进程少于两个，本任务每卡至多一条，独立 CPU 评分至多两条。真实源权重检查通过立即继续。出现分片、模型、数值、目录冲突或执行失败时停止新派发，保留部分输出及其他健康进程。共 34 个调度项，保存同侧源缓存、每版本末步权重、时间记录、留出诊断、预测、独立评分和组内比较。

```sh
cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261221-phase1-lcd6-shared-front-wisig-lora-m12-r01-release || exit 1; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu lcd6_shared_dispatch.py > controller.log 2>&1 < /dev/null & echo $!
```

## 技术中断与替代

WiSig 三组均在首次优化前的 read_bank 触发 ValueError。PyTorch 2.1 对 mmap 要求字符串文件名。调度停止，LoRa 正在执行的预处理健康结束，两侧各 8 个源分片，新增训练权重及预测均为 0。 已完成本地复现、针对性修复和 N607 原环境实读，转入[新运行](../20261221-phase1-lcd6-shared-front-wisig-lora-m12-r02/report.md)。
