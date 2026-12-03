---
library_name: transformers
pipeline_tag: text-generation
language: en
tags: [llama, small-language-model, jetson]
datasets: [HuggingFaceFW/fineweb-edu, HuggingFaceTB/cosmopedia, HuggingFaceTB/finemath, TinyGSM/TinyGSM]
---

# mishka-135m-base

134.5M-parameter Llama-style base model (SmolLM2-135M shape: 30 layers, hidden 576, GQA 9/3 heads, SmolLM2 tokenizer, 2048 context), pretrained from scratch on a Jetson AGX Orin 64 GB.

- Data: same 2B curated tokens as mishka-33m-base: ~35% FineWeb-Edu (edu score 4+), ~30% Cosmopedia (math, stories, how-tos, Khan/OpenStax), ~20% FineMath-4plus, ~15% TinyGSM; exact-deduped.
- Training: 7,629 steps x 262k tokens, AdamW lr 3e-3 warmup-stable-decay, bf16 autocast.
- Base model only; see mishka-135m for the chat version. GGUF: `mishka-135m-base-f16.gguf`, `mishka-135m-base-q8_0.gguf`.
