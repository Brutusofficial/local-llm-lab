#!/usr/bin/env bash
# Day 1: convert Qwen3.5-2B to GGUF, quantize it three ways, measure speed and perplexity.
# Run from the repo root with llama.cpp built in ./llama.cpp (cmake -B build && cmake --build build --config Release -j)
set -e
LLAMA=./llama.cpp/build/bin
mkdir -p models results

hf download Qwen/Qwen3.5-2B --local-dir models/qwen35-2b-orijinal
python llama.cpp/convert_hf_to_gguf.py models/qwen35-2b-orijinal --outtype bf16 --outfile models/qwen35-2b-bf16.gguf

for q in Q8_0 Q4_K_M Q2_K; do
  $LLAMA/llama-quantize models/qwen35-2b-bf16.gguf models/qwen35-2b-$q.gguf $q
done
ls -lh models/qwen35-2b-*.gguf | tee results/model_sizes.txt

$LLAMA/llama-bench \
  -m models/qwen35-2b-bf16.gguf -m models/qwen35-2b-Q8_0.gguf \
  -m models/qwen35-2b-Q4_K_M.gguf -m models/qwen35-2b-Q2_K.gguf \
  2>/dev/null | tee results/benchmarks_2b.md

[ -d wikitext-2-raw ] || bash llama.cpp/scripts/get-wikitext-2.sh
for q in bf16 Q8_0 Q4_K_M Q2_K; do
  echo -n "$q: "
  $LLAMA/llama-perplexity -m models/qwen35-2b-$q.gguf -f wikitext-2-raw/wiki.test.raw \
    -c 512 --chunks 100 2>&1 | grep "Final estimate"
done | tee results/perplexity_2b.txt
