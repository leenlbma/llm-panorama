#!/usr/bin/env python3
"""Verify repository structure, markdown docs, and asset completeness."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_DOCS = [
    "docs/00-overview.md",
    "docs/01-transformer-bpe.md",
    "docs/02-rope-yarn.md",
    "docs/03-mha-gqa-mla.md",
    "docs/04-moe.md",
    "docs/05-3d-parallel-zero.md",
    "docs/06-lora-qlora.md",
    "docs/07-ppo-dpo.md",
    "docs/08-grpo-rlvr.md",
    "docs/09-flash-paged-attention.md",
    "docs/10-speculative-quantization.md",
    "docs/11-hnsw-react.md",
    "docs/PINNED_COLLECTION_POST.md",
]

def main() -> int:
    missing = [p for p in REQUIRED_DOCS if not (ROOT / p).is_file()]
    cover = ROOT / "assets/covers/collection_cover.jpg"
    studio = ROOT / "studio/llm_algorithm_cards_studio.html"
    if not cover.is_file():
        missing.append("assets/covers/collection_cover.jpg")
    if not studio.is_file():
        missing.append("studio/llm_algorithm_cards_studio.html")

    card_count = len(list((ROOT / "assets/cards").rglob("*.jpg")))
    svg_count = len(list((ROOT / "assets/diagrams").rglob("*.svg")))

    if missing:
        print("MISSING FILES:")
        for m in missing:
            print(f"  - {m}")
        return 1

    print(f"OK: All {len(REQUIRED_DOCS)} docs, master cover, and card studio verified.")
    print(f"Included HD cards: {card_count} | Standalone SVG diagrams: {svg_count}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
