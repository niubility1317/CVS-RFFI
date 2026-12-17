# 2026-12-17 N607 存储清理

清理范围限于 N607 的 `~/2510044040/CV-SincNet`。按文件实际分配块扣除本次审计目录，净回收约 **159.95 GiB**。共享分区 `/home` 的可用空间从 942.91 GiB 变为 1100.21 GiB，实测变化 157.29 GiB。期间有其他任务在写入，分区变化还受目录、文件系统元数据等影响。

|处理对象|数量|原分配空间|保留内容|
|---|---:|---:|---|
|10 月 PAMF 发布 TAR 副本|127|123.44 GiB|本机原包或可解压出相同内容的 Zstandard 文件|
|训练增强缓存|3811 组|34.89 GiB|源数据、方法代码、请求、物理 ID、场景与完成记录|
|冻结权重副本|372 对|2.00 GiB|同一行的两个文件路径，内容共享一个 inode|

审计目录占 0.38 GiB，已扣除。适用范围为本次逐项确认的清单。未清空整个历史目录，未改动原始数据、独有权重、正式预测、评分或在运行的实验。目录盘点为抽样，未对全服务器做穷尽检查。

## 核验与恢复

- **VERIFIED**。逐个读取远端 TAR 和本机原包或完整解压流，比对 SHA-256、大小，删除前核对远端 inode、时间、占用、属主与活动引用。独立连接检查原路径均已移除。按[恢复清单](restore_map.csv)在本机 `E:/type10-7` 下取 retained，local_zstd 先解压，校验后将原包传回服务器原相对路径。保留本机恢复副本。
- **VERIFIED**。仅处理 20261023 的 practical residual 控制器 r03 已停止服务的有标签源训练增强缓存。本机交付记录见 `automation_reports/CV-SincNet/20261023-phase1-practical-residual-full2x2-m600-r01/report.md`。逐组核对请求、完成状态、输入存在及活动引用。除可再生的 x.npy 外，五个文件逐字节归档读回后移除。独立检查原路径、ZIP 成员和 CRC。服务器 `local_artifacts/cleanup_20261217/augmentation_metadata.zip` 内按缓存相对路径存放记录。需要重建时，在原发布环境中取对应 complete.json 的 request，指定新的空 cache_root，调用 `experiments.practical_full_2x2.cache.produce(request)`。保留原 stop 标志，禁止在旧目录单独恢复完成标记。未重跑历史训练或重新生成缓存。
- **VERIFIED**。对 10 月 23、24、27 日三个已冻结实验中同一行的 segment50 与 source 最终权重逐字节比对，仅对相同文件原子替换为硬链接。再次核对两个路径的 inode 和内容摘要。两个路径共享写入，保持只读使用。需要独立副本时，先复制到新文件，校验后再替换对应路径，避免原地写入。

## 执行记录

本机证据位于 `local_artifacts/project_file_management/20261217_n607/`，服务器证据目录为 `local_artifacts/cleanup_20261217/`。各类 JSON 为处理前清单，events 为完成记录。清理脚本见 [n607_retire_20261217.py](../../../tools/n607_retire_20261217.py)。在服务器项目根目录运行，前期清单由脚本首版生成，处理与独立读回使用修订版。TAR 对照来自 `sha256sum pamf_*.tar` 和本机解压校验。命令记录供追溯，勿直接重放。

```text
nice -n 15 python3 local_artifacts/cleanup_20261217/n607_retire_20261217.py cache plan
nice -n 15 python3 local_artifacts/cleanup_20261217/n607_retire_20261217.py weights plan
nice -n 15 python3 local_artifacts/cleanup_20261217/retire_v2.py <weights|cache|tar> apply
nice -n 15 python3 local_artifacts/cleanup_20261217/retire_v2.py <weights|cache|tar> verify
```
