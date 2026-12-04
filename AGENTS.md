# Circuit Transformer 训练性能

## CPU 和 GPU 并行

- 优先把 JSON/AIG 解析、逻辑等价性校验、NPN 变换和 DFS 编码放到离线数据准备，训练复用已有的 mmap 数据分片。保留 `pin_memory=True` 和 `to(device, non_blocking=True)`，紧凑编码的位置在 GPU 上展开。
- 新训练配置先预热并实测稳定段。用 `nvidia-smi dmon -s pucmt` 检查双卡负载和 PCIe 传输，再用短时 `torch.profiler` CPU/CUDA trace 区分 DataLoader 取数、H2D、前后向、优化器和 NCCL 等待。比较时固定训练数据、模型、全局 batch 和验证频率，记录 circuits/s、每步耗时、显存和 CPU 内存。
- 若 GPU 因下一批数据未就绪而空闲，先对比每个 rank 的 DataLoader worker 数 0、1、2。启用 worker 时用 spawn 和 `prefetch_factor=2` 作为起点。开启 `persistent_workers` 时跨 epoch 复用 DataLoader，通过 sampler 更新每轮顺序。控制进程内线程数并检查 RAM、`/dev/shm`。若 trace 显示 H2D 或位置解码仍阻塞计算，再用独立 CUDA stream 预取下一批，消费前同步 stream 并正确记录张量生命周期。
- 若 CPU 等待 GPU，优先定位逐步同步点。长草稿训练可检查 `rooted_tails` 的 CUDA `nonzero()`、梯度计数的 `.item()` 和日志同步。可考虑离线生成可复用的根节点与合法尾部索引，保持原有掩码和按有效 token 归一化的语义。将纯统计取数合并到日志窗口，保留必要的训练检查和多卡间一致的更新顺序。
- 若 profiling 确认 CPU 的数值循环占主要耗时，先尝试 NumPy 向量化或批量索引。适合 Numba 的数组循环可用 `@njit(cache=True)`，先预热 JIT，再校验输出与原实现一致并测端到端吞吐。单独统计首次编译开销。已使用 NumPy 向量运算的 collate、文件 I/O 和 GPU 计算优先检查各自的瓶颈。

## 长草稿双 V100 基准

2026-11-30 的续训使用完整 30 万条电路，每卡 batch 2048，全局 batch 4096。训练稳定段两张 V100 的 12 次 1 秒采样均显示 100% SM 利用率，每步约 3 秒。对同一分片的随机批次做独立 CPU 测量，预热后 20 批的读取加 collate 中位数为 6.2 毫秒，测量范围到 CPU tensor 为止。该配置优先沿用当前 mmap 和异步拷贝的数据路径。若换数据格式、batch 或硬件，重新测量后再决定是否增加 worker 或引入 Numba。

## 后续实验的 batch 设置

- 默认采用当前设备和执行路径已有记录的最大通过 batch。若实验明确指定有效 batch 或更新次数，按该实验配置运行。模型、精度、序列宽度或显卡负载变化时，先用实际输入短跑复核，遇到显存不足时降到下一档已验证配置。
- 沐曦 C550 64 GiB。冻结主干前向加草稿头训练用每卡 10,496 条电路，带 KV cache 的批量前向用 4,352 条电路，单独更新长草稿头的容量为 811,008 个片段。片段 batch 以实际可用数据和训练所需的更新次数为上限。前两项压测按序列宽度 199 进行。
- Tesla V100 32 GiB。冻结主干加长草稿头训练采用已跑完的每卡 2,048 条电路。两卡各 2,048，梯度累积 1 次，有效 batch 为 4,096。
- 现有 5/7 节点草稿轨迹采集和端到端核对接口按每次 1 条电路运行。实现跨电路批量解码后，单独验证其等价性、吞吐和最大 batch，再补充记录。
- 容量边界、吞吐和适用的执行路径见 [BATCH_CAPACITY.md](BATCH_CAPACITY.md)。
