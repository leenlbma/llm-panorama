# 第 09 篇：《不改数学也能提速数倍：FlashAttention 与 PagedAttention》

## 一、痛点钩子：算力在发呆，显存在漏水

1. **带宽墙（Memory-Bound）**：H100 FP16 算力高达 **989 TFLOPS**，HBM3 带宽仅 **3.35 TB/s**，而片上 SRAM 带宽高达 **30+ TB/s**。标准 Attention 反复将 $N \times N$ 中间矩阵读写 HBM，属于典型的访存受限：Tensor Core 大量时间在空等数据搬运。
2. **显存碎片墙**：线上无法预知请求长度，按最大长度预分配连续显存，vLLM 论文实测既有系统只有 20.4%–38.2% 的 KV Cache 显存真正存了 Token，其余死在碎片和预留里。

## 二、架构图解

![FlashAttention 与 PagedAttention 架构](../assets/diagrams/09-flash-paged-attention.svg)

## 三、核心原理与两个关键机制

### 1. FlashAttention：Tiling 分块 + Online Softmax

$$m_{\text{new}} = \max(m_{\text{old}},\, m_{\text{cur}}),\qquad \ell_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}}\ell_{\text{old}} + e^{m_{\text{cur}} - m_{\text{new}}}\ell_{\text{cur}}$$

- QKV 切块进 SRAM 单 Kernel 融合算完，永不落地 $N \times N$ 矩阵，显存从 $O(N^2)$ 降至 $O(N)$。
- 反向只存标量 $(m, \ell)$ 现场重算，省掉 HBM 搬运反而提速；FA-3 在 H100 上进一步引入异步 TMA 与原生 FP8。
- 原论文实测：GPT-2 上 Attention 计算提速 7.6×，端到端训练提速约 3×。

### 2. PagedAttention（vLLM）：操作系统虚拟内存分页

- 逻辑连续、物理打散：将 KV Cache 切分为固定大小的 Block（如 16 Token/块），通过页表（Block Table）按需动态挂载，将显存浪费压到 **< 4%**（vLLM 官方博客数据）。
- 解锁 **Prefix Caching（零拷贝前缀共享）**与 **Copy-on-Write**，配合 Continuous Batching 将并发吞吐推高 2–4 倍。

## 四、工程 Trade-off 矩阵

| 系统方案 | 解决的底层瓶颈 | 数学等价性 | 核心工程收益 | 典型局限与边界 |
| :--- | :--- | :--- | :--- | :--- |
| **Standard Attention** | 无（基线） | 基线 | 自定义 Mask 零门槛 | $O(N^2)$ 显存爆炸、卡死 HBM 带宽 |
| **FlashAttention (2/3)** | **SRAM 与 HBM 带宽墙** | **100% 精确无损** | Attention 计算最高 7.6×、端到端训练约 3×（FA-1 论文），显存 $O(N)$ | 非结构化稀疏 Mask 改写 CUDA Kernel 难 |
| **PagedAttention** | **高并发 KV 碎片墙** | **100% 精确无损** | 显存利用率 >96%，解锁前缀共享 | 查页表让 Attention kernel 慢约 20–26%（vLLM 论文实测），靠更大 Batch 换回 2–4× 总吞吐 |
| **FlashDecoding / FlashInfer** | **超长文 Decode 并行** | **100% 精确无损** | 单 Token 解码沿 KV 长度并行归约 | 极短序列（<512）切分开销可能抵消收益 |

## 五、一句话心法

**算法决定理论下限，系统决定真实成本——FlashAttention 榨干片上 SRAM 带宽，PagedAttention 榨干 HBM 空间利用率。**
