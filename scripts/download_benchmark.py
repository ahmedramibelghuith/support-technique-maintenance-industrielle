#!/usr/bin/env python3
"""Télécharge le jeu de test Industrial-Instruction (Panasonic, 1 000 questions, quelques Mo).

Source  : https://huggingface.co/datasets/Parssky/industrial-instruction-dataset
Licence : CC BY-NC 4.0 (usage non commercial, citer Bakhtiari et al., 2026).
"""

from pathlib import Path

import httpx

# Révision figée : les résultats restent comparables si le jeu est mis à jour.
REVISION = "894b5104d5cdf40cb55eec2fe0ba704745f539f0"
URL = f"https://huggingface.co/datasets/Parssky/industrial-instruction-dataset/resolve/{REVISION}/pana_qa_v1/test-00000-of-00001.parquet"
TARGET = Path("data/benchmarks/panasonic_qa_test.parquet")

TARGET.parent.mkdir(parents=True, exist_ok=True)
response = httpx.get(URL, follow_redirects=True, timeout=120)
response.raise_for_status()
TARGET.write_bytes(response.content)
print(f"{TARGET} ({len(response.content) / 1e6:.1f} Mo)")
