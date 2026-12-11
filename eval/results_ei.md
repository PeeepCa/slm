# Expert iteration (mishka-135m-ei)

Gate = Q8_0 GGUF via llama-server, greedy. GSM8K test first 200; RAG = eval/rag_questions.jsonl with Simple Wikipedia top-2.
Accepted if GSM8K beats the best so far and RAG >= start - 2. Best: `runs/mishka-135m-math/final`.

| round | gsm8k/200 | rag/100 | examples | result |
| --- | --- | --- | --- | --- |
| 0 | 17 | 45 | - | start (runs/mishka-135m-math/final) |
| 1 | 14 | 45 | 1747 | rejected |
| 2 | 14 | 46 | 1701 | rejected |
