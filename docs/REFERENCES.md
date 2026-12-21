# 参考资料与数据出处

正文与卡片中的关键数字出处如下。厂商或作者自报的数字已注明来源，未找到可靠出处的数字已改为定性说法。

## 第 01 篇 · 分词词表
- Llama 3 词表 128K：Meta, *The Llama 3 Herd of Models*, arXiv:2407.21783
- GPT-4o 的 o200k_base 词表约 200K、Gemma 词表约 256K：公开分词器文件统计

## 第 02 篇 · YaRN
- Peng et al., *YaRN: Efficient Context Window Extension of Large Language Models*, arXiv:2309.00071：Llama 2 扩到 64K / 128K，所需 token 比此前方法少约 10 倍，训练步数少约 2.5 倍，用不到原预训练数据 0.1% 的数据微调

## 第 03 篇 · MLA
- DeepSeek-AI, *DeepSeek-V2*, arXiv:2405.04434：KV Cache 比 DeepSeek 67B 减少 93.3%；MLA 效果优于 MHA

## 第 04 篇 · MoE 负载均衡
- Wang et al., *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts*, arXiv:2408.15664（2024 年 8 月，DeepSeek-AI）
- DeepSeek-AI, *DeepSeek-V3 Technical Report*, arXiv:2412.19437，§2.1.2：采用无辅助损失均衡策略，同时保留一个“complementary sequence-wise balance loss”

## 第 06 篇 · QLoRA
- Dettmers et al., *QLoRA*, arXiv:2305.14314：NF4 明显优于 FP4 与 Int4；双重量化每参数省约 0.37 bit
- Sebastian Raschka, *Practical Tips for Finetuning LLMs Using LoRA*（magazine.sebastianraschka.com）：7B 模型上 QLoRA 省约 33% 显存，训练时间增加约 39%

## 第 07 篇 · RLHF 训练耗时
- NVIDIA NeMo-Aligner 文档（Accelerated RLHF）：未优化时 Rollout 生成最多可占训练时间的 90%

## 第 08 篇 · GRPO / DAPO
- DeepSeek-AI, *DeepSeek-R1*, arXiv:2501.12948；*DeepSeekMath*, arXiv:2402.03300（GRPO）
- OpenAI o1 的训练方法未公开

## 第 09 篇 · FlashAttention / PagedAttention
- Dao et al., *FlashAttention*, arXiv:2205.14135：GPT-2 上 Attention 计算提速 7.6×，端到端训练约 3×
- Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention*, arXiv:2309.06180：既有系统 KV Cache 显存有效利用率仅 20.4%–38.2%；PagedAttention kernel 比 FasterTransformer 慢 20–26%（§7.1）；整体吞吐提升 2–4×
- vLLM 官方博客（2023-06）：显存浪费低于 4%
- OpenAI Cookbook《Prompt Caching 201》：Prompt Caching 最多可把首 Token 延迟降低约 80%

## 第 10 篇 · 量化
- Lin et al., *AWQ*, arXiv:2306.00978：只保护约 1% 的显著权重（按激活分布挑选）即可大幅降低量化误差
- NVIDIA H100 产品资料：SXM 版稠密 FP8 约 1979 TFLOPS、FP16 约 989 TFLOPS（官网标的 3958 / 1979 含稀疏加速）
- DeepSeek-V3 Technical Report §3.3：FP8 训练相对 BF16 的损失误差始终低于 0.25%
- vLLM 文档（FP8）：计算能力低于 8.9 的显卡（如 A100）运行 FP8 模型时，走 W8A16 权重量化（FP8 Marlin）

## 第 11 篇 · RAG
- Barnett et al., *Seven Failure Points When Engineering a Retrieval Augmented Generation System*, arXiv:2401.05856（文档缺失、关键文档未排进前列等检索侧失败点）
- Cormack et al., *Reciprocal Rank Fusion*, SIGIR 2009（k = 60）
