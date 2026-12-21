<div align="center">

# 大模型核心算法全景：从第一性原理到工程落地

**LLM Algorithms Panorama: From First Principles to Production Engineering**

[![Episodes](https://img.shields.io/badge/Episodes-12%20Complete-0066FF?style=flat-square)](#全系列目录)
[![Visual Cards](https://img.shields.io/badge/Visual%20Cards-3%3A4%20Keynote%20Style-111111?style=flat-square)](#视觉卡片资产与工作室)
[![Code License](https://img.shields.io/badge/Code%20License-MIT-blue?style=flat-square)](LICENSE)
[![Content License](https://img.shields.io/badge/Content%20License-CC%20BY--NC--SA%204.0-lightgrey?style=flat-square)](CONTENT_LICENSE.md)

<br/>

<img src="assets/covers/collection_cover.jpg" alt="大模型核心算法全景 12 篇完结合集封面" width="420" />

**[在线阅读 → leenlbma.github.io/llm-panorama](https://leenlbma.github.io/llm-panorama/)**

</div>

> **大模型时代没有玄学。** 从百亿训练显存爆炸，到百万字长文本、慢思考推理、单 Token 成本砍半，每一次代际跃迁背后，都是**数学第一性原理与硬件工程 Trade-off 的极致平衡**。

本项目系统梳理了现代大语言模型（LLM）全栈核心算法，按**架构破局 → 训练进化 → 推理榨干 → 系统外挂**四大模块共 12 篇展开。每篇统一采用**五段式高密度工程体例**（反直觉痛点账本 → 极简架构图解 → 1–2 个核心公式翻译 → 工程 Trade-off 矩阵 → 一句话心法），并配套 `3:4` 极简白底 Apple Keynote 风格图解卡片与本地交互式卡片编辑器。

## 全系列目录

| 编号 | 模块 | 标题 | 核心算法 | 文档 | 图解卡片 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **00** | 序篇 | [一张图看懂大模型全栈算法地图](docs/00-overview.md) | 全栈算力杠杆坐标系 | [阅读](docs/00-overview.md) | `assets/cards/00-overview/` |
| **01** | 架构破局 | [为什么是 Transformer 统一了 AI？以及 Token 背后的语言压缩哲学](docs/01-transformer-bpe.md) | Self-Attention, BPE | [阅读](docs/01-transformer-bpe.md) | `assets/cards/01-transformer-bpe/` |
| **02** | 架构破局 | [复数旋转如何让大模型记住百万字？拆解 RoPE 与 YaRN](docs/02-rope-yarn.md) | RoPE, NTK, YaRN | [阅读](docs/02-rope-yarn.md) | `assets/cards/02-rope-yarn/` |
| **03** | 架构破局 | [当显存撞墙：从 MHA、GQA 到 MLA 的注意力瘦身史](docs/03-mha-gqa-mla.md) | MHA, MQA, GQA, MLA | [阅读](docs/03-mha-gqa-mla.md) | `assets/cards/03-mha-gqa-mla/` |
| **04** | 架构破局 | [万亿参数如何只花百亿算力？拆解 MoE 稀疏路由与防坍塌博弈](docs/04-moe.md) | MoE, Shared Experts, Aux-Loss-Free | [阅读](docs/04-moe.md) | `assets/cards/04-moe/` |
| **05** | 训练进化 | [万卡集群怎么协作？拆解 3D 并行与 ZeRO / FSDP 显存切割术](docs/05-3d-parallel-zero.md) | DP/TP/PP, ZeRO-1/2/3, FSDP | [阅读](docs/05-3d-parallel-zero.md) | `assets/cards/05-3d-parallel-zero/` |
| **06** | 训练进化 | [只改 1% 参数如何驯服百亿模型？拆解 LoRA 与 QLoRA 的低秩哲学](docs/06-lora-qlora.md) | LoRA, QLoRA, NF4, DoRA | [阅读](docs/06-lora-qlora.md) | [6 张高清图](assets/cards/06-lora-qlora/) |
| **07** | 训练进化 | [如何教 AI 懂人性？从 PPO 到 DPO 的偏好对齐演进](docs/07-ppo-dpo.md) | SFT, RLHF/PPO, DPO, SimPO | [阅读](docs/07-ppo-dpo.md) | [6 张高清图](assets/cards/07-ppo-dpo/) |
| **08** | 训练进化 | [推理模型如何学会慢思考？拆解 GRPO 与 RLVR](docs/08-grpo-rlvr.md) | GRPO, RLVR, DAPO, Dr.GRPO | [阅读](docs/08-grpo-rlvr.md) | [6 张高清图](assets/cards/08-grpo-rlvr/) |
| **09** | 推理榨干 | [不改数学也能提速数倍：FlashAttention 与 PagedAttention](docs/09-flash-paged-attention.md) | Online Softmax, Tiling, vLLM | [阅读](docs/09-flash-paged-attention.md) | [6 张高清图](assets/cards/09-flash-paged-attention/) |
| **10** | 推理榨干 | [推理成本砍半：投机解码与低比特量化（AWQ / FP8）实战](docs/10-speculative-quantization.md) | EAGLE, MTP, AWQ, FP8 | [阅读](docs/10-speculative-quantization.md) | [6 张高清图](assets/cards/10-speculative-quantization/) |
| **11** | 系统外挂 | [给大模型装上外脑与行动力：HNSW 混合检索与 ReAct 智能体](docs/11-hnsw-react.md) | HNSW, BM25, RRF, ReAct | [阅读](docs/11-hnsw-react.md) | [6 张高清图](assets/cards/11-hnsw-react/) |

## 仓库结构

```text
llm-panorama/
├── README.md                              # 项目主页与 12 篇总导航
├── LICENSE                                # 代码与工具开源协议 (MIT)
├── CONTENT_LICENSE.md                     # 图文内容开源协议 (CC BY-NC-SA 4.0)
├── CONTRIBUTING.md                        # 贡献指南与提交流程
├── docs/                                  # 12 篇技术文章与合集发布文案
│   ├── 00-overview.md ... 11-hnsw-react.md
│   ├── PINNED_COLLECTION_POST.md          # 全系列置顶总目录与社交发帖文案
│   └── REFERENCES.md                      # 关键数字的论文与官方出处
├── index.html                             # 在线预览页（GitHub Pages）
├── assets/
│   ├── covers/collection_cover.jpg        # 12 篇完结合集 3:4 置顶总封面
│   ├── thumbs/                            # 预览页用的卡片缩略图（600×800）
│   ├── diagrams/                          # 每篇 1 张白底矢量 SVG 架构图（共 12 张）
│   └── cards/                             # 3:4 竖版 Apple Keynote 高清卡片
│       └── 00-overview/ ... 11-hnsw-react/        # 每篇 6 张，共 72 张高清卡片
├── studio/
│   └── llm_algorithm_cards_studio.html    # 第 00 序篇卡片编辑器 & 高清导出工具（纯前端）
└── scripts/
    └── verify_repo.py                     # 仓库链接与资源完整性校验脚本
```

## 视觉卡片资产与工作室

1. **内置高清卡片**：`assets/cards/` 已完整收录第 00–11 篇共 72 张 `3:4` 竖版高清卡片（`1752×2336`，每篇 `card_01.jpg` ~ `card_06.jpg`）以及 1 张全系列完结合集总封面。
2. **零依赖本地卡片工作室**：直接用浏览器打开 [`studio/llm_algorithm_cards_studio.html`](studio/llm_algorithm_cards_studio.html)，即可编辑第 00 序篇卡片的文案、实时预览并一键导出 `1× / 2×` 高清 PNG，无需安装任何 Node/Python 依赖。
3. **发布前一键体检**：
   ```bash
   python3 scripts/verify_repo.py
   ```

## 参考资料

正文与卡片中关键数字的论文和官方出处见 [docs/REFERENCES.md](docs/REFERENCES.md)。

## 获取项目

```bash
git clone https://github.com/leenlbma/llm-panorama.git
cd llm-panorama
python3 scripts/verify_repo.py
```

## 开源协议

- **代码与工具**（`studio/`、`scripts/`）：基于 [MIT License](LICENSE) 开源。
- **技术文章、图解与卡片内容**（`docs/`、`assets/`）：基于 [CC BY-NC-SA 4.0](CONTENT_LICENSE.md) 共享，欢迎署名转载与二次学习分享。
