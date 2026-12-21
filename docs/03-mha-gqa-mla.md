# 第 03 篇：《当显存撞墙：从 MHA、GQA 到 MLA 的注意力瘦身史》

## 一、痛点钩子：320 GB 的 KV Cache 显存黑洞

自回归推理必须把历史所有 Token 的 $K, V$ 缓存下来。假设一个 70B 模型全用标准 MHA（80 层、64 头、128 维、FP16；实际 Llama 2/3 70B 已改用 GQA），**单 Token 的 KV Cache 占用高达 2.5 MB**。一旦跑 128K 长上下文，**单条请求的 KV Cache 就高达 320 GB**——直接塞满 4 张 80GB GPU，连并发 Batch 都开不起来。

## 二、核心原理与关键公式

1. **MQA / GQA（分组共享键值）**：多个 Query 头共享同一组 Key/Value 头（如 64 个 Q 头共享 8 组 KV 头），KV Cache 直接压缩 **4–8 倍**，几乎不掉精度，成为 Llama-3 / Qwen 主流标配。
2. **MLA（Multi-Head Latent Attention · DeepSeek）**：把高维 $K, V$ 联合投影压缩进一个极低维的潜向量 $c_t^{KV}$（如 512 维），推理时**只缓存 $c_t^{KV}$**，配合解耦 RoPE（64 维）和矩阵吸收（将上投影矩阵合并进 $W_Q / W_O$）：

$$c_t^{KV} = W^{DKV} h_t,\qquad k_t^C = W^{UK} c_t^{KV},\qquad v_t^C = W^{UV} c_t^{KV}$$

DeepSeek-V2 报告：KV Cache 比自家稠密模型 DeepSeek 67B 减少 **93.3%**；若按 V2 的配置与标准 MHA 比，每 Token 每层只缓存 576 维、约为 MHA 的 **1/57**。论文同时报告 MLA 效果优于 MHA。

## 三、工程 Trade-off 矩阵

| 注意力架构 | KV Cache 压缩比 | 表达能力上限 | 工程复杂度与边界 |
| :--- | :--- | :--- | :--- |
| **MHA** | 1×（基线） | 高 | 长上下文显存瞬间爆炸，推理并发极低 |
| **MQA** | 极高（$n_h\times$） | 易掉点、训练易抖 | 仅用于极端显存受限的老一代模型 |
| **GQA** | **4–8×** | 逼近 MHA | 实现极简，生态与推理框架兼容最好 |
| **MLA** | **约 57×（DeepSeek-V2 配置，相对 MHA）** | **论文报告优于 MHA** | 矩阵吸收与解耦 RoPE 对推理 Kernel 定制要求高 |

## 四、一句话心法

**KV Cache 瘦身不是省几行代码，而是决定长上下文能否开出十倍并发吞吐的生死线。**
