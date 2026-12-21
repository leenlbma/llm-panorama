# 第 08 篇：《推理模型如何学会慢思考？拆解 GRPO 与 RLVR》

## 一、痛点钩子：人类裁判失灵，与压垮集群的 Critic 模型

面对奥赛数学与复杂系统代码，主观裁判与神经网络 Reward Model 一起失效：过程标注（PRM）太贵，且模型极易写出格式优雅的“伪证明”骗过 RM。与此同时，传统 PPO 里与 Actor 等大的 Critic 吃掉近一半显存，在数千 Token 长思维链中估计方差极大。

OpenAI o1 率先展示了“慢思考”的威力，但训练方法没有公开；DeepSeek-R1 则公开验证了一条可复现的破局路：**扔掉神经 RM 与 Critic，用客观可验证奖励（RLVR）搭配组内相对比较（GRPO）**。

## 二、架构图解

![GRPO + RLVR 组内自博弈架构](../assets/diagrams/08-grpo-rlvr.svg)

## 三、核心原理与两个关键公式

### 1. GRPO 组内相对优势（彻底砍掉 Critic）

对同一问题并行采样 $G$ 条回答（如 16–64 条），拿真实均分当基准线做 Z-Score 归一化：

$$\hat{A}_i = \frac{r_i - \operatorname{mean}(\{r_1, r_2, \dots, r_G\})}{\operatorname{std}(\{r_1, r_2, \dots, r_G\}) + \varepsilon}$$

显存直接腰斩，且全对或全错时梯度自动清零，算力精准聚焦在“部分做对”的能力边界难题上。

### 2. GRPO 目标与 RLVR（0/1 硬规则验算）

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\!\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \min\!\Big(r_{i,t}(\theta)\hat{A}_i,\ \operatorname{clip}(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_i\Big)\right] - \beta\, \mathbb{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

奖励 $r_i$ 完全由确定性程序给出（数学符号等价校验 / 代码沙盒单元测试，对 1 错 0）+ `<think>` 格式分。无需人工反思示范，模型在海量试错中自发涌现出质疑、回溯与重算。

## 四、工程 Trade-off 矩阵

| 推理训练路线 | 显存与标注成本 | 核心机制 | 核心收益 | 典型失效边界 |
| :--- | :--- | :--- | :--- | :--- |
| **PPO + 神经 RM** | 极高（4 模型 + 人工） | Critic + 神经裁判 | 通用开放对话适配广 | 高难推理极易被伪证明刷分 |
| **PRM + MCTS** | 极高（过程逐行标注） | 过程打分 + 树搜索 | 单步定位错因剪枝 | 标注极贵、推理延迟成倍放大 |
| **原版 GRPO + RLVR** | **低（无 Critic/RM）** | 组内相对优势 + 规则验算 | 显存省半、自然涌现长思维链 | 存在长度偏置（错答越长负梯度越小）与后期熵坍塌 |
| **DAPO / Dr.GRPO** | **低（工业修正版）** | 去样本级长度归一 + Clip-Higher + 动态采样 | 抑制废话膨胀、保持探索熵 | 极度依赖高并发可验证沙盒吞吐 |

## 五、一句话心法

**预训练是在压缩人类历史知识，而 RLVR + GRPO 是给模型一把客观的尺子和足够的试错空间，让它把推理时的思考时间（Test-Time Compute）直接兑换成智商。**
