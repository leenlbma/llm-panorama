# 参考资料与数据出处

正文与卡片中的关键数字出处如下。厂商或作者自报的数字已注明来源，未找到可靠出处的数字已改为定性说法。

## 第 01 篇 · 分词词表
- Llama 3 词表 128K：Meta, *The Llama 3 Herd of Models*, arXiv:2407.21783
- GPT-4o 的 o200k_base 词表约 200K、Gemma 词表约 256K：公开分词器文件统计
- GPT-4 的 cl100k_base 分词器把 strawberry 切成 str / aw / berry（ID 496 / 675 / 15717）：tiktoken 实测
- Llama 3.2 1B：隐藏维 2048、词表 128,256、输入输出嵌入共享，嵌入参数约 2.6 亿，约占总参数（约 12.4 亿）的五分之一：Meta 模型配置文件

## 第 02 篇 · YaRN
- Peng et al., *YaRN: Efficient Context Window Extension of Large Language Models*, arXiv:2309.00071：Llama 2 扩到 64K / 128K，所需 token 比此前方法少约 10 倍，训练步数少约 2.5 倍，用不到原预训练数据 0.1% 的数据微调
- Chen et al., *Extending Context Window of Large Language Models via Positional Interpolation*, arXiv:2306.15595：用约 1000 步微调把 LLaMA 扩到 32K
- RoPE base：Llama 3 为 500,000（arXiv:2407.21783），Qwen2 为 1,000,000（模型配置文件）

## 第 03 篇 · MLA
- DeepSeek-AI, *DeepSeek-V2*, arXiv:2405.04434：KV Cache 比 DeepSeek 67B 减少 93.3%；MLA 效果优于 MHA
- 同上：MLA 每 Token 每层缓存 512 维压缩向量 + 64 维解耦 RoPE Key（共 576 维），相当于只有 2.25 组的 GQA

## 第 04 篇 · MoE 负载均衡
- Wang et al., *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts*, arXiv:2408.15664（2024 年 8 月，DeepSeek-AI）
- DeepSeek-AI, *DeepSeek-V3 Technical Report*, arXiv:2412.19437，§2.1.2：采用无辅助损失均衡策略，同时保留一个“complementary sequence-wise balance loss”

## 第 05 篇 · ZeRO / 并行
- Rajbhandari et al., *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*, arXiv:1910.02054：混合精度 Adam 静态显存 16Ψ；ZeRO-1 / ZeRO-2 显存约降 4× / 8× 且通信量与数据并行相同，ZeRO-3 通信量约 1.5 倍
- DeepSeek-V3 Technical Report §3.2.1：DualPipe 双向流水线

## 第 06 篇 · QLoRA
- Dettmers et al., *QLoRA*, arXiv:2305.14314：NF4 明显优于 FP4 与 Int4；双重量化每参数省约 0.37 bit
- Sebastian Raschka, *Practical Tips for Finetuning LLMs Using LoRA*（magazine.sebastianraschka.com）：7B 模型上 QLoRA 省约 33% 显存，训练时间增加约 39%

## 第 07 篇 · RLHF 训练耗时
- NVIDIA NeMo-Aligner 文档（Accelerated RLHF）：未优化时 Rollout 生成最多可占训练时间的 90%

## 第 08 篇 · GRPO / DAPO
- DeepSeek-AI, *DeepSeek-R1*, arXiv:2501.12948；*DeepSeekMath*, arXiv:2402.03300（GRPO）
- OpenAI o1 的训练方法未公开
- Yu et al., *DAPO*, arXiv:2503.14476：Clip-Higher（ε_high = 0.28）、Dynamic Sampling、Token 级损失
- Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective*（Dr. GRPO）, arXiv:2503.20783：去掉按回答长度与标准差的归一化以消除长度偏置

## 第 09 篇 · FlashAttention / PagedAttention
- Dao et al., *FlashAttention*, arXiv:2205.14135：GPT-2 上 Attention 计算提速 7.6×，端到端训练约 3×
- Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention*, arXiv:2309.06180：既有系统 KV Cache 显存有效利用率仅 20.4%–38.2%；PagedAttention kernel 比 FasterTransformer 慢 20–26%（§7.1）；整体吞吐提升 2–4×
- vLLM 官方博客（2023-06）：显存浪费低于 4%
- OpenAI Cookbook《Prompt Caching 201》：Prompt Caching 最多可把首 Token 延迟降低约 80%
- Dao, *FlashAttention-2*, arXiv:2307.08691：A100 上达到理论峰值的 50%–73%
- Shah et al., *FlashAttention-3*, arXiv:2407.08608：H100 上 FP16 利用率约 75%，支持 FP8

## 第 10 篇 · 量化
- Lin et al., *AWQ*, arXiv:2306.00978：只保护约 1% 的显著权重（按激活分布挑选）即可大幅降低量化误差
- NVIDIA H100 产品资料：SXM 版稠密 FP8 约 1979 TFLOPS、FP16 约 989 TFLOPS（官网标的 3958 / 1979 含稀疏加速）
- DeepSeek-V3 Technical Report §3.3：FP8 训练相对 BF16 的损失误差始终低于 0.25%
- vLLM 文档（FP8）：计算能力低于 8.9 的显卡（如 A100）运行 FP8 模型时，走 W8A16 权重量化（FP8 Marlin）
- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, arXiv:2211.17192；Chen et al., *Accelerating LLM Decoding with Speculative Sampling*, arXiv:2302.01318：修改版拒绝采样保证输出分布不变
- Li et al., *EAGLE*, arXiv:2401.15077：特征层自投机解码，报告约 2.7–3.5× 加速

## 第 11 篇 · RAG
- Barnett et al., *Seven Failure Points When Engineering a Retrieval Augmented Generation System*, arXiv:2401.05856（文档缺失、关键文档未排进前列等检索侧失败点）
- Cormack et al., *Reciprocal Rank Fusion*, SIGIR 2009（k = 60）
- Malkov & Yashunin, *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs*, arXiv:1603.09320：近似对数复杂度的分层图检索
