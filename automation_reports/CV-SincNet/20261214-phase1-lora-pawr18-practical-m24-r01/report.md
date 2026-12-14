# LoRa practical PAWR-Net V18 与 24 个冻结识别器

## 预登记

用户指定截图原 8 行及 2026092701/02/03 三种子。RIEI 原版、DRIFT、IB-RFF、SDG、Receiver-agnostic RFFI、STAR、PAMF 无增强及星地增强各 3 行。保持原 F 训练和默认分类头。W24 仅 PAMF。原始分数来自 20261213-phase1-lora-five-direct-m15-r01、20261213-phase1-lora-star-direct-m3-r01、20261213-phase1-lora-pamf18-direct-m3-r01、20261213-phase1-lora-pamf18-sat-m3-r02。检查源冻结记录、模型版本、种子及相同 lora_rx5_main_v1:392005 数据角色。STAR 仍按原 clean/sg BN 推理。

仅继承 V18 代码，前端和独立教师不加载旧权重。新 W24 full_lr_strong 教师从零训练，骨干构造种子 2026092701，训练随机种子 2026121461，固定 E104，不读 V 或目标。源 L 2800 与隐藏身份的 U 25200。恢复训练 U 独立模拟 practical，时延 1900 步，DURA 和实增益从零同时 3200 步，1800 包，三联反事实剔除时延不一致，消相关及局部配准各 2400 步。沿用 20261214-phase1-pawr-v18-crosschannel-s2026122450-r01 的 V18 重训接口，额外训练时延估计，以原始接收为直通。重新拟合四折参考比较器和直通控制，替代历史继承的多级比较与保护参数。另 960 包 4 次观察，教师只用源 clean 伪类，边际剂量 0.3/0.6/1.2%，240 包校准保留。主随机种子 2026121462，各子程序沿用原固定种子。单套前端，三种子离散度只反映 F。

冻结后 clean 与 6 个 Full practical 视图均恢复，原生 8192 点，每景 15 RX × 2000 包，同一 IQ 复用。独立本机逐整行评分，先六景等权再跨种子样本标准差。该目标集已曝光。上游未使用历史恢复参数，本次是重训变体，不继承原版成绩。

- Git 3e9e6197125c01820ea20620ea7647cabdabcaa8。工作目录 E:/codex/home/worktrees/lora-five-20261213/standard_ce_baselines_20261010，N607 /home/szu2070436088/2510044040/CV-SincNet/releases/20261214-phase1-lora-pawr18-practical-m24-r01-release，/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python，FP32。
- 启动 C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 -u E:/type10-7/local_artifacts/20261214-phase1-lora-pawr18-practical-m24-r01/publish.py。独立评分 C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 -u -m experiments.pamf_lora_main.pawr_lora24 collect E:/type10-7 "G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers"。
- 输出 /home/szu2070436088/2510044040/CV-SincNet/runs/20261214-phase1-lora-pawr18-practical-m24-r01，本地 E:/type10-7/local_artifacts/20261214-phase1-lora-pawr18-practical-m24-r01。预期 teacher、front、restored、predictions 和 readout。详见 experiment.json。
- GPU 0–7 每卡一个本任务，含其他训练计最多两个。按可用显存动态派发。 真实源 smoke 失败、协议/输入不符、非有限值、缓存或 worker 技术失败时停止派发并保留已有结果，健康进程自然完成。无性能停止或重排。
- 输入拒绝检查及双支路梯度检查通过。独立 P1 指出同步与旁路基准不一致，已以原始接收修正。启动第一步为真实冻结 F 仅源检查，独立进程退出后开始训练。

## 已替换

用户指定星地增强版 PAMF 教师。已撤下旧教师后续识别派发，原缓存不进入评分。新登记为 20261214-phase1-lora-pawr18-practical-m24-r02。
