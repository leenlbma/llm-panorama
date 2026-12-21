# 第 07 篇：《如何教 AI 懂人性？从 PPO 到 DPO 的偏好对齐演进》

## 一、痛点钩子：SFT 的“盲区”与 PPO 的四倍显存墙

做完指令微调（SFT）的大模型，其实只是一个极其听话的“复读机”。交叉熵损失对所有 Token 一视同仁，500 字回复漏掉关键的一个“不”字，Loss 几乎毫无波动；且 SFT 只教模仿标准答案，不教分清好坏。

引入 **RLHF + PPO** 后，70B 集群立刻撞上**四倍显存墙**：Actor、Reference、Reward Model、Critic 四个百亿模型同时驻留显存，静态显存飙至 **~2.5 TB**，且在线采样（Rollout）慢、极易出现钻裁判漏洞的 Reward Hacking。

## 二、架构图解

![PPO vs DPO 架构对比](../assets/diagrams/07-ppo-vs-dpo.svg)

## 三、核心原理与两个关键公式

### 1. PPO：拴着安全绳的在线策略攀爬

$$L^{\text{PPO}}(\theta) = \mathbb{E}_t \left[ \min\left( r_t(\theta)\hat{A}_t,\ \text{clip}(r_t(\theta),\, 1-\epsilon,\, 1+\epsilon)\hat{A}_t \right) \right] - \beta\, D_{\text{KL}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right)$$

- **优势函数 $\hat{A}_t$**：Critic 逐 Token 计算超额收益，只奖励“比平均预期更好”的动作。
- **裁剪保险丝 $\text{clip}(1\pm\epsilon)$**：单步概率比偏离超 $\pm 20\%$ 直接截断梯度，防止训崩。
- **KL 橡皮筋**：将策略拴在 SFT 基座上，抑制 Reward Hacking。

### 2. DPO：把强化学习折叠成一行分类损失

将带 KL 约束的最优策略解析解代入 Bradley-Terry 偏好模型，最难算的配分函数 $\log Z(x)$ 在减法中**恰好抵消**：

$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \right]$$

彻底砍掉 Reward Model、Critic 和在线采样，离线预计算参考概率后，单模型即可稳定跑完对齐。

## 四、工程 Trade-off 矩阵

| 对齐方案 | 显存与算力开销 | 采样形态 | 核心工程收益 | 典型失效边界 |
| :--- | :--- | :--- | :--- | :--- |
| **SFT** | **最低（1 模型）** | 离线监督 | 快速灌注格式与指令遵循能力，收敛最稳 | 无法区分细粒度好坏，难设安全与风格边界 |
| **RLHF (PPO)** | 极高（4 模型 + Rollout） | **On-policy 在线** | 持续探索自身最新分布，复杂推理与安全上限最高 | 工程链极重、超参敏感，易刷分崩坏 |
| **DPO** | 低（2 模型，可缓存至 1） | Off-policy 离线 | 砍掉 RM 与 Critic，训练稳定如 SFT，中小团队首选 | 存在分布偏移；易把 $y_w$ 和 $y_l$ 绝对概率一起压低（需加 NLL 锚定） |
| **SimPO / ORPO** | **极低（彻底去 Ref）** | Off-policy 离线 | 长度归一化防啰嗦、省显存 | 缺少参考基座约束，学习率略大易跑偏 |

## 五、一句话心法

**SFT 教模型“怎么像人一样说话”，PPO 与 DPO 教模型“在千百种说法里分清好坏”；而 DPO 证明了——策略本身就藏着奖励函数的影子。**
