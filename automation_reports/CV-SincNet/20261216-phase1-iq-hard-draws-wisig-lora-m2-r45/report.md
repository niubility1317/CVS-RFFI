# 困难环境独立重放库

本次只生成源域训练观测。两侧都从原始 L 和未暴露身份的 U 取包，每侧排除 300 个已留出源包。WiSig 使用 r35 物理 ID 对齐后的接收机和存储行，LoRa 使用原始同侧接收机配对。两侧原 N5 各自只用于真实父权重无查询检查。

| 侧 | 干净物理包 | 新增低郊 | 新增低城 | 新增合计 |
| --- | ---: | ---: | ---: | ---: |
| WiSig | 62700 | 125400 | 250800 | 376200 |
| LoRa | 27700 | 55400 | 110800 | 166200 |

此前每个物理包在六种场景均有两份候选，本次新增六份。总库按郊区高、中、低和城区高、中、低顺序变为 2、2、4、2、2、6。每份候选含一对接收波形与去除新增噪声的接收信号，同次保存每 64 点的十六项物理量。新增模拟器键 2026121701，按同接收机物理配对共享干扰实现，不混用两个数据集。

执行提交 50f337c9ee89ca0cd919952508ff3b2ffd70500c。N607 工作目录 /home/szu2070436088/2510044040/CV-SincNet/releases/20261216-phase1-iq-hard-draws-wisig-lora-m2-r45-release，唯一输出 /home/szu2070436088/2510044040/CV-SincNet/runs/20261216-phase1-iq-hard-draws-wisig-lora-m2-r45。CPU 两侧分别 8、12 个子进程，CUDA 关闭。原始索引错误、非有限值、仿真或检查点异常停止该侧，保留健康进程。输出 draws.npy、trace.npy、complete.json，双侧完成后合并 remote_complete.json。

执行 `cd /home/szu2070436088/2510044040/CV-SincNet/releases/20261216-phase1-iq-hard-draws-wisig-lora-m2-r45-release; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nohup /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -Bu hard_draws.py > controller.log 2>&1 < /dev/null &`。
