# 第 09 篇：《不改数学也能提速数倍：FlashAttention 与 PagedAttention》

## 一、痛点钩子：算力在发呆，显存在漏水

第 08 篇刚把模型的“慢思考”训出来，推理引擎团队立刻面临两座硬件大山：

第一座山叫**带宽墙（Memory-Bound）**。以 NVIDIA H100 SXM 为例，FP16 稠密矩阵乘算力约 **989 TFLOPS**，但 HBM3 显存带宽只有 **3.35 TB/s**；相比之下，芯片内部紧挨着计算核心的 SRAM 虽然只有几十 MB，带宽却高出约一个数量级。标准 Attention 每算一次 $QK^T$，都要把庞大的 $N \times N$ 中间矩阵写回慢速 HBM，再读出来算 Softmax，再写回 HBM，再读出来乘 V——这是典型的访存受限：昂贵的 Tensor Core 大量时间在空等数据搬运。

第二座山叫**显存碎片墙**。高并发线上服务里，引擎根本不知道用户这次会吐出 200 字还是 8000 字的思维链。传统推理框架只能按最大长度提前给每个请求划一整块**连续显存**，内部碎片、预留浪费与外部空洞叠加——vLLM 论文实测，既有系统里只有 **20.4%–38.2%** 的 KV Cache 显存真正存了 Token，大批请求被迫排队。

**FlashAttention** 与 **PagedAttention** 联手证明了一件硬核的事：不改任何一行数学定义（结果精确等价），只把 GPU 存储层级与操作系统虚拟内存玩透，就能把训练与推理速度拉高数倍。

## 二、架构图解：SRAM 分块融合 vs. 显存分页映射

![FlashAttention 与 PagedAttention 架构](../assets/diagrams/09-flash-paged-attention.svg)

## 三、核心原理与两个关键机制

### 1. FlashAttention：分块（Tiling）+ Online Softmax 在线重标定

标准 Attention 之所以要把 $N \times N$ 矩阵写回慢速 HBM，是因为 Softmax 有一项全局耦合：必须看完整行的所有元素，才能确定最大值 $m$ 和分母指数和 $\ell$。

FlashAttention 用 **Online Softmax** 的增量修正打破了这个死结——把 Q、K、V 切成能塞进高速 SRAM 的小块，每拉进一块 K、V，就实时更新当前最大值 $m$、分母 $\ell$ 与累计输出 $O$：

$$m_{\text{new}} = \max(m_{\text{old}},\, m_{\text{cur}}),\qquad \ell_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}}\ell_{\text{old}} + e^{m_{\text{cur}} - m_{\text{new}}}\ell_{\text{cur}}$$

$$O_{\text{new}} = \frac{e^{m_{\text{old}} - m_{\text{new}}}\,\ell_{\text{old}}\,O_{\text{old}} + e^{m_{\text{cur}} - m_{\text{new}}}\,\tilde{P}_{\text{cur}} V_{\text{cur}}}{\ell_{\text{new}}}$$

其中 $\tilde{P}_{\text{cur}} = \exp(S_{\text{cur}} - m_{\text{cur}})$ 是当前块未归一化的注意力权重。翻译成工程直觉有三条：

- **单 Kernel 算子融合，中间矩阵不落地**：$QK^T \to \text{Softmax} \to PV$ 全部在片上 SRAM 内一气呵成，不把 $N \times N$ 矩阵写回 HBM。额外显存从 $O(N^2)$ 降到线性 $O(N)$，HBM 读写次数减少最多约 9 倍（FA-1 论文）。
- **反向传播“以算换存”反倒更快**：训练前向不存巨大的注意力权重，只存两个很小的统计量 $(m, \ell)$；反向时直接在 SRAM 里重算。虽然 FLOPs 略增，但省掉了漫长的 HBM 搬运时间，实际耗时（Wall-clock Time）反而缩短。原论文实测：GPT-2 上 Attention 计算提速 7.6×，端到端训练提速约 3×。
- **硬件代际演进（FA-1 → FA-2 → FA-3）**：FA-2 减少非矩阵乘运算、改为沿序列维度并行，在 A100 上把算力利用率推到最高约 73%；FA-3 针对 H100 引入异步 TMA 搬运、Producer / Consumer Warp 流水线重叠以及原生 FP8，在 H100 上 FP16 利用率达到约 75%。

### 2. PagedAttention（vLLM）：把操作系统虚拟内存搬进 GPU

FlashAttention 解决了“单次计算怎么快”，**PagedAttention** 解决的则是“高并发下显存怎么不漏水”。

它的核心哲学直接借自操作系统虚拟内存：**逻辑上连续的 KV Cache，物理上彻底打散。**

- **固定大小物理块（KV Block）+ 页表（Block Table）**：把显存预先切成固定大小的块（例如每块存 16 个 Token 的 KV）。每个请求维护一张很小的页表，记录“逻辑第 0、1、2 块分别存在物理哪几个槽位”。生成到哪里就动态挂一个新块，告别按最大长度预分配。
- **显存浪费压到 4% 以下**：只有最后一个没写满的 Block 存在很小的尾部碎片（vLLM 官方博客数据）。省出来的显存立刻可以塞进更大的并发 Batch，配合 **Continuous Batching（连续批处理：有请求结束就立刻插入新请求）**，论文实测把系统总吞吐推高 2–4 倍。
- **Prefix Caching 与 Copy-on-Write（写时复制）**：100 个用户共用同一份长 System Prompt，或推理模型做并行采样时，所有请求在页表里直接指向**同一批物理 KV Block**，零拷贝共享；只有分叉写出不同 Token 时才按需复制新块。

## 四、工程 Trade-off 矩阵

| 系统方案 | 解决的底层瓶颈 | 数学等价性 | 核心工程收益 | 典型局限与边界 |
| :--- | :--- | :--- | :--- | :--- |
| **Standard Attention** | 无（基线实现） | 基线 | 代码直观、任意自定义 Mask 零门槛 | $O(N^2)$ 显存，大量时间卡在 HBM 带宽 |
| **FlashAttention（2/3）** | **片上计算与 HBM 带宽墙** | **精确等价** | Attention 计算最高 7.6×、端到端训练约 3×（FA-1 论文），显存 $O(N)$ | 为任意非结构化稀疏 Mask 定制 CUDA Kernel 门槛很高 |
| **PagedAttention（vLLM）** | **高并发 KV 显存碎片墙** | **精确等价** | 显存浪费 <4%，解锁前缀共享与超大并发 | 查页表让 Attention kernel 慢约 20–26%（vLLM 论文实测），靠更大 Batch 换回 2–4× 总吞吐 |
| **FlashDecoding / FlashInfer** | **超长上下文 Decode 并行不足** | **精确等价** | 在单 Token 解码阶段沿 KV 长度切分、并行归约，明显降低超长上下文的解码延迟 | 序列很短时，切分归约的开销可能抵消收益 |

工程落地的标准组合拳已经很清晰：**训练与 Prefill 阶段靠 FlashAttention 吃满 Tensor Core，线上高并发 Decode 阶段靠 PagedAttention + FlashInfer / FlashDecoding 吃满显存容量与带宽**——两者完全正交，叠加使用也不损精度。

## 五、一句话心法与下篇预告

**算法决定理论下限，系统决定真实成本——FlashAttention 榨干的是片上 SRAM 带宽，PagedAttention 榨干的是 HBM 空间利用率，两者联手才让长文本与慢思考推理真正用得起。**

但走到这里，“数学精确等价”的系统红利已经被吃得差不多了。在逐 Token 自回归解码（Decode）阶段，每吐一个字依然要把整个 70B / 671B 级权重从 HBM 搬进计算核一遍——**只要权重本身还是 16-bit、每次依然只吐 1 个词，硬件的物理天花板就锁在那里。**

想把线上推理成本再砍掉一半，就必须跨出“逐词生成”的舒适区：用小模型先猜、大模型并行验（**投机解码**），再把 16-bit 权重压进 8-bit 甚至 4-bit（**FP8 / AWQ 量化**）。下一篇（第 10 篇），我们拆解推理榨干模块的终极省钱利器——**《推理成本砍半：投机解码与低比特量化（AWQ / FP8）实战》**。
