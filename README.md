# Local LLM Lab

Running, quantizing and fine-tuning an open-weight LLM end to end on a 16 GB MacBook, with every step measured.

**In short:** I ran Qwen 3.5 (2B and 9B) fully offline on a MacBook Pro (M5, 16 GB), built llama.cpp from source, quantized the model myself to 8, 4 and 2 bits and measured what each step costs. I then fine-tuned the 2B model with LoRA to summarize Turkish economy news, checked the gain against a fair baseline, and served the 4-bit result locally through an OpenAI-style API.

| | Result |
|---|---|
| 4-bit quantization (Q4_K_M) | 67% smaller and ~2.5x faster than the original, perplexity +3.9% |
| 2-bit quantization (Q2_K) | perplexity ~6x higher: the model breaks |
| LoRA fine-tuning (0.49% of parameters, ~10 min on a free Colab T4) | ROUGE-L 0.18 → 0.28, summary length 58 → 28 words (target ~25) |
| Fine-tuned model, 4-bit, on the MacBook | ROUGE-L 0.29, 50 test articles summarized in 49 s |

Fine-tuned model (GGUF): https://huggingface.co/Brutusresmi/qwen35-2b-turkish-econ-summary-GGUF

---

## Setup

- MacBook Pro, Apple M5, 16 GB unified memory (macOS lets the GPU use ~12.7 GB)
- Ollama, llama.cpp (built from source, Metal backend), Python 3
- Google Colab free tier (Tesla T4) for training, with Unsloth, TRL and transformers 5.2
- Models: [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) and Qwen 3.5 9B (Q4_K_M)

## 1. Running models locally: Ollama vs llama.cpp

Same model (Qwen 3.5 9B, 4-bit), two runtimes:

| Runtime | File | Memory | Generation speed |
|---|---|---|---|
| Ollama (MLX runner) | 7.6 GB | 7.7 GB, 100% GPU | ~33 tokens/s (single interactive run) |
| llama.cpp (Metal), `llama-bench` | 5.7 GB GGUF | | 21.9 tokens/s generation, 591 tokens/s prompt |

- Generation on a Mac is memory-bandwidth bound: every new token reads all the weights once. With ~153 GB/s and a 5.7 GB file, the ceiling is ~27 tokens/s, and llama.cpp reached ~80% of it.
- Ollama's 33 tokens/s is above that ceiling. The model has a multi-token-prediction (MTP) layer, so Ollama is probably using speculative decoding. The two numbers are not a like-for-like comparison.
- Running llama-server without a context limit made the Mac swap and freeze: the model supports 262K tokens and the server reserved memory for it. `-c 8192` fixed it.

## 2. Inside the model

`scripts/inspect_safetensors.py` reads the safetensors header (no extra libraries) and counts parameters by component:

| Component | Parameters | Share |
|---|---|---|
| MLP (SwiGLU: gate / up / down) | 943.7 M | 41.5% |
| Token embedding (vocab 248,320 × 2,048, tied with the output layer) | 508.6 M | 22.4% |
| Attention / Gated DeltaNet | 481.9 M | 21.2% |
| Vision encoder | 331.4 M | 14.6% |
| Norms and other | 8.5 M | 0.4% |
| **Total** | **2.27 B** | |

- 24 layers in a 3:1 pattern: 18 Gated DeltaNet (linear attention with a fixed-size state) and 6 full attention layers. That is how the model supports a 262K context.
- Full attention uses grouped-query attention (8 query heads, 2 key/value heads), which makes the KV cache 4x smaller.
- One extra MTP layer predicts the token after next. llama.cpp loads it but ignores it in normal inference.
- The numbers check out by hand: MLP = 3 × 6144 × 2048 × 25 layers (24 + MTP) = 943.7 M.

## 3. Quantization: what each bit costs

Qwen 3.5 2B, converted with `convert_hf_to_gguf.py`, quantized with `llama-quantize`, measured with `llama-bench` and `llama-perplexity` (WikiText-2, 100 chunks of 512 tokens). Script: `scripts/quantize_and_benchmark.sh`.

| Version | Size | Generation | Prompt processing | Perplexity |
|---|---|---|---|---|
| BF16 (original) | 3.62 GB | 32.4 t/s | 1,470 t/s | 12.41 |
| Q8_0 | 1.92 GB | 55.2 t/s (1.7x) | 2,780 t/s | 12.42 (+0.1%) |
| **Q4_K_M** | **1.22 GB** | **82.7 t/s (2.5x)** | 2,676 t/s | **12.89 (+3.9%)** |
| Q2_K | 0.93 GB | 102.7 t/s (3.2x) | 2,771 t/s | 72.65 (~6x) |

What I took from it:
- **8-bit is lossless in practice** (the difference is inside the ±0.22 error bar).
- **4-bit is the sweet spot**, which is why Q4_K_M is the default almost everywhere. "M" means mixed precision: the quantizer kept the embedding table and some sensitive matrices at 6 bits and small tensors (norms, DeltaNet decay parameters) in F32. The average was 5.4 bits per weight.
- **2-bit breaks a 2B model.** I had guessed +40–60% perplexity; the real number was +486%. Small models are much more sensitive to aggressive quantization, and measuring beat guessing.
- Going from 4 to 2 bits only shrank the file by 24%, because Q2_K keeps critical tensors (like the embeddings, ~25% of this model) at higher precision.
- Generation speed follows file size (bandwidth bound); prompt processing is compute bound, so it barely changes below 8 bits.

## 4. Fine-tuning: Turkish economy news summarization

### Data

Source: [HTV-News](https://huggingface.co/datasets/nihalzk/HTV-News), 173,179 Turkish news articles with title, summary and full text. The site has no category field, so I filtered by title keywords. Script: `scripts/prepare_data.py`.

| Step | Articles left |
|---|---|
| Economy keywords in the title (inflation, interest rate, dollar, central bank, BIST ...) | 4,550 |
| Crime / celebrity noise removed | 4,367 |
| Duplicates removed (also prevents train/test leakage) | 4,229 |
| Length filter (80–500 words of text, 10–50 words of summary) | 2,969 |
| Summaries that copy the article's opening removed (**23%** of them) | 2,272 |
| Sampled: 405 train + 45 validation + 50 test | 500 |

The copy filter matters: on news sites the "summary" is often the first sentence. Training on those would teach the model to copy, not to summarize.

### Training

Script: `finetune/finetune_qwen35_lora.py` (Colab, free T4).

- LoRA, rank 16, alpha 16, on q/k/v/o and gate/up/down projections: 10.9 M trainable parameters (0.49% of 2.22 B)
- 16-bit LoRA, not QLoRA: Unsloth advises against 4-bit training for Qwen 3.5
- Effective batch 8 (2 × 4 gradient accumulation), 2 epochs (102 steps), learning rate 2e-4, AdamW 8-bit
- Loss only on the summary tokens (`train_on_responses_only`); prompt built exactly as at inference, thinking disabled
- The T4 has no bf16 and the model was unstable in fp16, so training ran in fp32: ~10 minutes

| Step | Training loss | Validation loss |
|---|---|---|
| 20 | 1.151 | 1.301 |
| 40 | 1.026 | 1.264 |
| 60 | 1.043 | **1.254** |
| 80 | 1.003 | 1.265 |
| 100 | 1.020 | 1.263 |

![Loss curve](results/finetune/loss.png)

Validation loss stopped improving after the first epoch while training loss kept falling: one epoch would have been enough for 405 examples.

### Results

Same 50 test articles, greedy decoding.

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Avg. length |
|---|---|---|---|---|
| Base model (Colab, 16-bit) | 0.221 | 0.099 | 0.178 | 58.4 words |
| Base model, fair control (adapter off, same EOS config) | 0.221 | 0.099 | 0.178 | 58.4 words |
| Fine-tuned (Colab, 16-bit) | 0.315 | 0.170 | 0.275 | 27.9 words |
| **Fine-tuned, Q4_K_M, MacBook (llama-server)** | **0.324** | **0.181** | **0.288** | **25.1 words** |

- During training the model's EOS token was re-aligned with the tokenizer's. Since that alone could explain shorter outputs, I re-ran the base model with the adapter disabled and the new settings: identical scores, so the gain comes from training.
- The 4-bit model on the Mac did not lose quality (the small rise is within noise for 50 examples) and summarized all 50 articles in 49 s, against ~3 minutes on the T4.
- ROUGE is computed with a small implementation of my own, because the common `rouge_score` package strips Turkish characters (ç, ğ, ş, ı, ö, ü).

### What the scores don't show

Reading the outputs one by one:
- **Format and length were learned well.** The base model wrote long paragraphs and ignored "1–2 sentences"; the fine-tuned model writes one or two tight sentences.
- **Meaning still drifts.** On a test article about a discount on red meat, the model wrote "a discount on cattle". On a fresh article from a different news site (a strategist on Borsa Istanbul), it summarized the main point well but turned a condition ("if BIST 100 breaks 11,900, a new uptrend can start") into a fact ("after reaching 11,900"), and turned "is needed" into "is expected".

Fine-tuning taught the model what a summary looks like, not how to read better. A 2B model's comprehension is the limit, and ROUGE measures word overlap, not factual accuracy. In a finance setting this model would need human review.

## 5. Other observations about small local models

- **Hallucination on facts:** asked about Bugs Bunny in Turkish, the 9B model invented almost every fact (creators, dates, even "garlic cucumbers" instead of carrots). Knowledge is compressed into the weights, and small models fill gaps with plausible-sounding tokens. Asking in Turkish made it worse.
- **Context contamination:** asking the same question again in the same chat, the model copied its own earlier mistakes ("as in my previous answer..."). A new chat with thinking on gave the correct direction (positive correlation between inflation and policy rates).
- **Reasoning mode costs time:** a simple question took 1,236 tokens and ~40 s with thinking on, versus ~60 tokens and ~5 s with it off. Thinking fixes logic errors, but it cannot create knowledge the weights don't have.

## Reproduce

```bash
# 1) llama.cpp
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build && cmake --build build --config Release -j && cd ..
pip install -r llama.cpp/requirements.txt

# 2) Day 1: quantization + benchmarks
bash scripts/quantize_and_benchmark.sh

# 3) Day 2: data -> Colab training -> merged model back to models/qwen35-2b-ozet-merged
python scripts/prepare_data.py
#    run finetune/finetune_qwen35_lora.py in Colab (see the notes at the top of the file)

# 4) Convert, quantize and serve the fine-tuned model
python llama.cpp/convert_hf_to_gguf.py models/qwen35-2b-ozet-merged --outtype bf16 --outfile models/qwen35-2b-ozet-bf16.gguf
./llama.cpp/build/bin/llama-quantize models/qwen35-2b-ozet-bf16.gguf models/qwen35-2b-ozet-Q4_K_M.gguf Q4_K_M
./llama.cpp/build/bin/llama-server -m models/qwen35-2b-ozet-Q4_K_M.gguf --port 8080 -c 4096 \
  --chat-template-kwargs '{"enable_thinking":false}'
python scripts/eval_local.py        # ROUGE on the test set through the local API

# or with Ollama
ollama create qwen2b-ozet -f Modelfile && ollama run qwen2b-ozet
```

## Repository layout

```
README.md
Modelfile                          Ollama config (same prompt format as training)
scripts/
  ollama_api_test.py               call a local model from Python
  inspect_safetensors.py           parameter count by component from the file header
  quantize_and_benchmark.sh        GGUF conversion, quantization, speed and perplexity
  prepare_data.py                  dataset filtering and train/test split
  eval_local.py                    ROUGE evaluation through llama-server's OpenAI API
finetune/
  finetune_qwen35_lora.py          Colab training, evaluation and merge
results/
  model_sizes.txt, benchmarks_2b.md, benchmarks_9b.md, perplexity_2b.txt
  finetune/loss.png
hf/                                Hugging Face model card + Ollama template, system prompt and params
```

## Limitations and next steps

- One news source, so the model may pick up that outlet's style and framing. The system prompt asks for neutral summaries, but the training data decides.
- The keyword filter is noisy: some crime and celebrity stories that mention "dollar" or "bank" got through.
- 50 test articles and a word-overlap metric. A factual-consistency check (by a larger model or by hand) would be the next evaluation.
- Small fixes left on the table: one epoch instead of two, and cleaning scraping artifacts (missing spaces after full stops).
- Next: compare with TÜBİTAK's Turkish-first BİLGE models, whose tokenizer splits Turkish into far fewer tokens per word.

## Credits and licenses

- Qwen 3.5 by Alibaba (Apache 2.0)
- HTV-News dataset by nihalzk (tagged CC-BY-4.0; the card asks for research use only, so the data is not redistributed here)
- WikiText-2 for perplexity
- llama.cpp, Ollama, Unsloth, Hugging Face TRL and PEFT
