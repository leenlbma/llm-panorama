<div align="center">

# 大模型核心算法全景：从第一性原理到工程落地

**LLM Algorithms Panorama: From First Principles to Production Engineering**

[![Articles](https://img.shields.io/badge/Articles-12-0066FF?style=flat-square)](#全系列目录)
[![Cards](https://img.shields.io/badge/Cards-72-111111?style=flat-square)](#卡片预览)
[![Code License](https://img.shields.io/badge/Code-MIT-blue?style=flat-square)](LICENSE)
[![Content License](https://img.shields.io/badge/Content-CC%20BY--NC--SA%204.0-lightgrey?style=flat-square)](CONTENT_LICENSE.md)

<img src="assets/covers/collection_cover.jpg" alt="大模型核心算法全景合集封面" width="360" />

**[在线阅读](https://leenlbma.github.io/llm-panorama/)** · [参考资料](docs/REFERENCES.md) · [勘误反馈](https://github.com/leenlbma/llm-panorama/issues)

</div>

## 这是什么

一套讲解大语言模型核心算法的中文系列文章，共 12 篇，覆盖模型结构、训练、推理优化，以及检索与智能体系统：Transformer、RoPE、MLA、MoE、ZeRO、LoRA、DPO、GRPO、FlashAttention、投机解码、AWQ / FP8、HNSW、ReAct 等。

每篇围绕三个问题展开：这个算法要解决什么工程问题，核心公式或机制是什么，代价和适用边界在哪里。文中的关键数字都可以在 [参考资料](docs/REFERENCES.md) 里找到论文或官方出处。

每篇包含：

- **一篇文章**（约 3,000 字），结构统一：背景 → 架构图解 → 核心原理 → 工程 Trade-off 矩阵 → 小结与下篇预告
- **一张架构图**（SVG），对比新旧方案
- **六张图解卡片**（3:4 竖版，1752×2336），适合在手机上翻阅或分享

## 适合谁读

- 想系统了解大模型底层原理的工程师和学生
- 做模型训练、推理部署或 AI 应用，需要做技术选型的人

需要了解神经网络和矩阵运算的基本概念。每个公式后面都有逐项的文字解释。

## 全系列目录

<table>
<thead><tr><th>#</th><th>文章</th><th>关键词</th></tr></thead>
<tbody>
<tr><td colspan="3"><b>序篇</b>　全系列导读</td></tr>
<tr><td>00</td><td><a href="docs/00-overview.md">大模型全栈算法地图：四个模块与三个工程瓶颈</a></td><td>全系列导读</td></tr>
<tr><td colspan="3"><b>模块一 · 架构破局</b>　模型结构如何兼顾表达能力、并行效率与显存</td></tr>
<tr><td>01</td><td><a href="docs/01-transformer-bpe.md">Transformer 与 BPE：自注意力为何取代 RNN，文本如何切成 Token</a></td><td>Self-Attention, BPE</td></tr>
<tr><td>02</td><td><a href="docs/02-rope-yarn.md">RoPE 与 YaRN：旋转位置编码与长上下文扩展</a></td><td>RoPE, NTK, YaRN</td></tr>
<tr><td>03</td><td><a href="docs/03-mha-gqa-mla.md">从 MHA、GQA 到 MLA：注意力机制如何压缩 KV Cache</a></td><td>MHA, MQA, GQA, MLA</td></tr>
<tr><td>04</td><td><a href="docs/04-moe.md">MoE 混合专家：稀疏路由与负载均衡</a></td><td>MoE, Shared Experts, Aux-Loss-Free</td></tr>
<tr><td colspan="3"><b>模块二 · 训练进化</b>　大规模训练、低成本微调与推理能力训练</td></tr>
<tr><td>05</td><td><a href="docs/05-3d-parallel-zero.md">3D 并行与 ZeRO / FSDP：分布式训练如何切分模型与显存</a></td><td>DP / TP / PP, ZeRO, FSDP</td></tr>
<tr><td>06</td><td><a href="docs/06-lora-qlora.md">LoRA 与 QLoRA：低秩微调的原理与实践</a></td><td>LoRA, QLoRA, NF4, DoRA</td></tr>
<tr><td>07</td><td><a href="docs/07-ppo-dpo.md">从 PPO 到 DPO：大模型的偏好对齐</a></td><td>RLHF / PPO, DPO, SimPO</td></tr>
<tr><td>08</td><td><a href="docs/08-grpo-rlvr.md">GRPO 与 RLVR：推理模型的强化学习训练</a></td><td>GRPO, RLVR, DAPO, Dr.GRPO</td></tr>
<tr><td colspan="3"><b>模块三 · 推理榨干</b>　显存带宽、显存碎片与单 Token 成本</td></tr>
<tr><td>09</td><td><a href="docs/09-flash-paged-attention.md">FlashAttention 与 PagedAttention：面向显存层级的注意力优化</a></td><td>Online Softmax, Tiling, vLLM</td></tr>
<tr><td>10</td><td><a href="docs/10-speculative-quantization.md">投机解码与低比特量化（AWQ / FP8）：降低推理成本的两条路径</a></td><td>EAGLE, MTP, AWQ, FP8</td></tr>
<tr><td colspan="3"><b>模块四 · 系统外挂</b>　实时知识与工具调用</td></tr>
<tr><td>11</td><td><a href="docs/11-hnsw-react.md">HNSW 混合检索与 ReAct 智能体：为大模型接入外部知识与工具</a></td><td>HNSW, BM25, RRF, ReAct</td></tr>
</tbody>
</table>

## 怎么读

**按顺序读**：从序篇开始，每篇结尾都会引出下一篇要解决的问题。

**按角色跳读**：

- **算法与模型研发**：第 01–04 篇（架构演进）、第 07–08 篇（DPO 与 GRPO）
- **Infra 与推理工程**：第 05 篇（分布式训练）、第 09–10 篇（FlashAttention、PagedAttention、投机解码与量化）
- **AI 应用与系统架构**：第 03 篇（长文本的显存成本）、第 11 篇（混合检索与 Agent）

**在线阅读**：[leenlbma.github.io/llm-panorama](https://leenlbma.github.io/llm-panorama/) 适配电脑和手机，支持深浅色切换，点击卡片可以看高清大图。

## 卡片预览

每篇的第一张卡片如下，点击进入对应文章。完整的 72 张卡片在 [`assets/cards/`](assets/cards/)。

<table>
<tr>
<td align="center" width="25%"><a href="https://leenlbma.github.io/llm-panorama/#/ep/00"><img src="assets/thumbs/00-overview/card_01.jpg" alt="00 大模型全栈算法地图"></a><br><sub>00 全栈算法地图</sub></td>
<td align="center" width="25%"><a href="https://leenlbma.github.io/llm-panorama/#/ep/01"><img src="assets/thumbs/01-transformer-bpe/card_01.jpg" alt="01 Transformer 与 BPE"></a><br><sub>01 Transformer 与 BPE</sub></td>
<td align="center" width="25%"><a href="https://leenlbma.github.io/llm-panorama/#/ep/02"><img src="assets/thumbs/02-rope-yarn/card_01.jpg" alt="02 RoPE 与 YaRN"></a><br><sub>02 RoPE 与 YaRN</sub></td>
<td align="center" width="25%"><a href="https://leenlbma.github.io/llm-panorama/#/ep/03"><img src="assets/thumbs/03-mha-gqa-mla/card_01.jpg" alt="03 MHA、GQA 与 MLA"></a><br><sub>03 MHA → GQA → MLA</sub></td>
</tr>
<tr>
<td align="center"><a href="https://leenlbma.github.io/llm-panorama/#/ep/04"><img src="assets/thumbs/04-moe/card_01.jpg" alt="04 MoE 混合专家"></a><br><sub>04 MoE 混合专家</sub></td>
<td align="center"><a href="https://leenlbma.github.io/llm-panorama/#/ep/05"><img src="assets/thumbs/05-3d-parallel-zero/card_01.jpg" alt="05 3D 并行与 ZeRO / FSDP"></a><br><sub>05 3D 并行与 ZeRO</sub></td>
<td align="center"><a href="https://leenlbma.github.io/llm-panorama/#/ep/06"><img src="assets/thumbs/06-lora-qlora/card_01.jpg" alt="06 LoRA 与 QLoRA"></a><br><sub>06 LoRA 与 QLoRA</sub></td>
<td align="center"><a href="https://leenlbma.github.io/llm-panorama/#/ep/07"><img src="assets/thumbs/07-ppo-dpo/card_01.jpg" alt="07 从 PPO 到 DPO"></a><br><sub>07 PPO → DPO</sub></td>
</tr>
<tr>
<td align="center"><a href="https://leenlbma.github.io/llm-panorama/#/ep/08"><img src="assets/thumbs/08-grpo-rlvr/card_01.jpg" alt="08 GRPO 与 RLVR"></a><br><sub>08 GRPO 与 RLVR</sub></td>
<td align="center"><a href="https://leenlbma.github.io/llm-panorama/#/ep/09"><img src="assets/thumbs/09-flash-paged-attention/card_01.jpg" alt="09 FlashAttention 与 PagedAttention"></a><br><sub>09 Flash / PagedAttention</sub></td>
<td align="center"><a href="https://leenlbma.github.io/llm-panorama/#/ep/10"><img src="assets/thumbs/10-speculative-quantization/card_01.jpg" alt="10 投机解码与低比特量化"></a><br><sub>10 投机解码与量化</sub></td>
<td align="center"><a href="https://leenlbma.github.io/llm-panorama/#/ep/11"><img src="assets/thumbs/11-hnsw-react/card_01.jpg" alt="11 HNSW 混合检索与 ReAct"></a><br><sub>11 HNSW 与 ReAct</sub></td>
</tr>
</table>

## 仓库结构

```text
llm-panorama/
├── index.html                     # 在线阅读站（GitHub Pages，直接读取 docs/ 下的文章）
├── docs/
│   ├── 00-overview.md … 11-hnsw-react.md   # 12 篇文章
│   ├── REFERENCES.md              # 关键数字的论文与官方出处
│   └── PINNED_COLLECTION_POST.md  # 合集置顶文案
├── assets/
│   ├── diagrams/                  # 12 张架构图（SVG）
│   ├── cards/                     # 72 张图解卡片（每篇 6 张，1752×2336）
│   ├── thumbs/                    # 阅读站用的卡片缩略图
│   └── covers/collection_cover.jpg  # 合集封面
├── studio/
│   └── llm_algorithm_cards_studio.html  # 序篇卡片编辑器，可导出高清 PNG
└── scripts/
    └── verify_repo.py             # 检查链接和图片资源是否完整
```

## 本地预览

阅读站通过 `fetch` 读取 Markdown，直接双击 `index.html` 打不开文章，需要起一个本地服务：

```bash
git clone https://github.com/leenlbma/llm-panorama.git
cd llm-panorama
python3 -m http.server 8000
# 浏览器打开 http://localhost:8000
```

修改文章或资源后，可以用 `python3 scripts/verify_repo.py` 检查有没有断链或缺图。

## 时效说明

内容更新至 2026 年 12 月。大模型领域变化很快，文中的工程实践和性能数字可能过时，以 [参考资料](docs/REFERENCES.md) 中的原始论文和官方文档为准。

## 参与贡献

发现错误或有补充，欢迎提 [Issue](https://github.com/leenlbma/llm-panorama/issues) 或 Pull Request，流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 开源协议

- **代码与工具**（`index.html`、`studio/`、`scripts/`）：[MIT License](LICENSE)
- **文章、架构图与卡片**（`docs/`、`assets/`）：[CC BY-NC-SA 4.0](CONTENT_LICENSE.md)，转载请署名，禁止商用，衍生作品需以相同协议共享
