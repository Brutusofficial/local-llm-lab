---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
language:
  - tr
pipeline_tag: text-generation
tags:
  - gguf
  - llama.cpp
  - ollama
  - lora
  - summarization
  - turkish
  - finance
---

# Qwen3.5-2B Turkish Economy News Summarizer (GGUF, Q4_K_M)

A learning project: [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) fine-tuned with LoRA to summarize Turkish economy news in 1–2 sentences, merged and quantized to 4-bit GGUF (1.2 GB) to run on a laptop.

Full write-up, code and measurements: https://github.com/Brutusofficial/local-llm-lab

## Results (50 held-out articles)

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Avg. length |
|---|---|---|---|---|
| Base Qwen3.5-2B | 0.221 | 0.099 | 0.178 | 58.4 words |
| This model (Q4_K_M, llama.cpp) | 0.324 | 0.181 | 0.288 | 25.1 words |

Reference summaries average ~25 words.

## How to run

**Ollama**

```bash
ollama run hf.co/Brutusresmi/qwen35-2b-turkish-econ-summary-GGUF
```

**llama.cpp**

```bash
llama-server -hf Brutusresmi/qwen35-2b-turkish-econ-summary-GGUF -c 4096 \
  --chat-template-kwargs '{"enable_thinking":false}'
```

Use the same prompt format as in training, with thinking disabled:

- System: `Sen bir ekonomi haberi editörüsün. Verilen haberi 1-2 cümlelik, tarafsız ve bilgi odaklı bir özetle anlat. Haberde olmayan bilgi ekleme.`
- User: `Haberi özetle:\n\n<article text>`

## Training

- Data: 405 Turkish economy articles (plus 45 validation) filtered from [HTV-News](https://huggingface.co/datasets/nihalzk/HTV-News) by title keywords, with duplicates, crime/celebrity noise and copy-of-first-sentence summaries removed
- LoRA r=16, alpha=16 on q/k/v/o and gate/up/down projections (0.49% of parameters), 2 epochs, lr 2e-4, effective batch 8, Unsloth on a free Colab T4 (~10 min)
- Merged to 16-bit, converted with llama.cpp's `convert_hf_to_gguf.py`, quantized with `llama-quantize` (Q4_K_M)
- Text only: the vision encoder of the base model is not included

## Limitations

- **Not reliable for facts.** The model learned the format and length of a good summary, but it sometimes shifts meaning: it can turn a condition into a fact ("if the index breaks 11,900" → "after reaching 11,900") or swap a detail. Do not use it without human review, especially for financial information.
- Trained on a single news outlet, so it may reflect that outlet's style and framing.
- The training data is used for research and learning purposes, following the dataset card; it is not redistributed here.
- Small evaluation set (50 articles) and a word-overlap metric (ROUGE) that does not measure factual accuracy.
