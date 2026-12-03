---
library_name: transformers
pipeline_tag: text-generation
language: en
tags: [llama, small-language-model, chat, jetson]
base_model: PeeepCa/mishka-33m-base
datasets: [openbmb/UltraChat, teknium/OpenHermes-2.5, roneneldan/TinyStories]
---

# mishka-33m

Chat version of [mishka-33m-base](https://huggingface.co/PeeepCa/mishka-33m-base): a 31.5M-parameter Llama-style model pretrained from scratch on a Jetson AGX Orin 64 GB, aimed at a Raspberry Pi Zero 2 W.

- SFT data: 200k UltraChat + 300k OpenHermes-2.5 + 50k TinyStories conversations, ChatML, loss on assistant turns only.
- Training: full fine-tune, 2 epochs (5,826 steps, ~0.76B tokens, packed 2048), lr 5e-4 cosine, 12.4 h.
- Final validation loss: 2.15.
- Chat format: ChatML (`<|im_start|>` / `<|im_end|>`); the template ships with the tokenizer and GGUF files.
- GGUF: `mishka-33m-f16.gguf`, `mishka-33m-q8_0.gguf`. Suggested sampling: temperature 0.6-0.7, top_p 0.9, repeat penalty 1.1.

Expect simple stories and short answers; arithmetic and code are unreliable at this size.
