# 参与贡献（Contributing Guide）

欢迎通过 Issue 或 Pull Request 共同打磨《大模型核心算法全景》！

## 欢迎贡献的方向
1. **勘误与公式校验**：修正文档中的数学推导细节、显存/算力账本估算或笔误。
2. **工程边界补充**：结合新硬件（如 Blackwell B200/GB200）或新推理/训练框架（vLLM、SGLang、Megatron-LM）补充实战 Trade-off。
3. **多语言翻译**：新增英文版（`docs/en/`）或其他语言版本。
4. **卡片模板扩展**：增强 `studio/llm_algorithm_cards_studio.html` 的排版组件与导出能力。

## 提交流程
1. Fork 本仓库并创建特性分支：`git checkout -b fix/typo-ep07`
2. 修改文档或脚本后，运行校验脚本确认无断链：
   ```bash
   python3 scripts/verify_repo.py
   ```
3. 提交清晰规范的 Commit（如 `docs(ep09): clarify FA-3 FP8 support on Hopper`）并发起 Pull Request。
