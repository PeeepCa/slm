---
library_name: transformers
pipeline_tag: text-generation
language: en
tags: [llama, small-language-model, jetson]
datasets: [HuggingFaceFW/fineweb-edu, HuggingFaceTB/cosmopedia, HuggingFaceTB/finemath, TinyGSM/TinyGSM]
---

# mishka-33m-base

31.5M-parameter Llama-style base model (8 layers, hidden 384, GQA 6/2 heads, SmolLM2 tokenizer, 2048 context), pretrained from scratch on a Jetson AGX Orin 64 GB.

- Data: 2B tokens, curated toward reasoning: ~35% FineWeb-Edu (edu score 4+), ~30% Cosmopedia (math, stories, how-tos, Khan/OpenStax), ~20% FineMath-4plus, ~15% TinyGSM; exact-deduped.
- Training: 7,629 steps x 262k tokens, AdamW lr 3e-3 warmup-stable-decay, bf16 autocast, 23.4 h.
- Final validation loss: 2.50.
- Base model only (no chat tuning yet). Load with `AutoModelForCausalLM.from_pretrained("models/mishka-33m-base")`.
