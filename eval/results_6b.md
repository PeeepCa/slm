# 6B-token models vs chat3 (Q8_0 GGUF via llama-server, greedy)

Same gate as the expert-iteration loop: first 200 GSM8K test problems (Python run by rag/calc.py) and
100 fact questions with Simple English Wikipedia RAG (eval/rag_questions.jsonl, top-2 chunks).

| Model | GSM8K /200 | RAG /100 |
| --- | --- | --- |
| mishka-135m-chat3 (2B tokens) | 10 | 46 |
| mishka-135m-6b (clean chat) | 2 | 47 |
| **mishka-135m-6b-math** | **19** | **51** |

bf16 (transformers) GSM8K for reference: chat3 17, 6b 2, 6b-math 25.
