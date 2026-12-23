"""
Day 2: LoRA fine-tuning of Qwen3.5-2B for Turkish economy-news summarization.

Run in Google Colab on a free T4 GPU:
  1. Open Unsloth's official Qwen3.5 (2B) notebook and run ONLY its installation cell
     (it installs Unsloth with transformers v5, which Qwen3.5 needs).
  2. Put data/train.jsonl and data/test.jsonl (from scripts/prepare_data.py) in DATA_DIR.
  3. Run this file cell by cell (the "# %%" markers).

Notes from the actual run:
  - Unsloth recommends 16-bit LoRA, not QLoRA, for Qwen3.5.
  - The T4 has no bf16, and the model is unstable in fp16, so Unsloth trained in fp32 (~10 min).
"""
# %% Load model
import json, re, time
from collections import Counter
from unsloth import FastLanguageModel

DATA_DIR = "/content/drive/MyDrive/llm-lab"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen3.5-2B",
    max_seq_length=2048,
    load_in_4bit=False,
    load_in_16bit=True,
    full_finetuning=False,
)

# %% ROUGE that keeps Turkish characters (rouge_score strips ç, ğ, ş ...)
def tok(t):
    t = t.replace("İ", "i").replace("I", "ı").lower()
    return re.findall(r"\w+", t)

def f1(common, n_hyp, n_ref):
    if common == 0: return 0.0
    p, r = common / n_hyp, common / n_ref
    return 2 * p * r / (p + r)

def rouge_n(ref, hyp, n):
    R = Counter(zip(*[ref[i:] for i in range(n)]))
    H = Counter(zip(*[hyp[i:] for i in range(n)]))
    return f1(sum((R & H).values()), sum(H.values()), sum(R.values()))

def rouge_l(ref, hyp):
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref)):
        for j in range(len(hyp)):
            dp[i+1][j+1] = dp[i][j] + 1 if ref[i] == hyp[j] else max(dp[i][j+1], dp[i+1][j])
    return f1(dp[-1][-1], len(hyp), len(ref))

with open(f"{DATA_DIR}/test.jsonl", encoding="utf-8") as f:
    test = [json.loads(s) for s in f]

def summarize(example):
    messages = example["messages"][:2]  # system + user, no answer
    prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    x = tokenizer(text=prompt, return_tensors="pt").to("cuda")
    y = model.generate(**x, max_new_tokens=150, do_sample=False)  # greedy -> reproducible
    return tokenizer.decode(y[0][x["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def evaluate(tag):
    FastLanguageModel.for_inference(model)
    out = []
    for ex in test:
        hyp, ref = summarize(ex), ex["messages"][2]["content"]
        R, H = tok(ref), tok(hyp)
        out.append({"ref": ref, "hyp": hyp, "r1": rouge_n(R, H, 1), "r2": rouge_n(R, H, 2),
                    "rl": rouge_l(R, H), "words": len(H)})
    with open(f"{DATA_DIR}/{tag}.jsonl", "w", encoding="utf-8") as f:
        for s in out: f.write(json.dumps(s, ensure_ascii=False) + "\n")
    avg = lambda k: sum(s[k] for s in out) / len(out)
    print(f"[{tag}] ROUGE-1 {avg('r1'):.3f} | ROUGE-2 {avg('r2'):.3f} | "
          f"ROUGE-L {avg('rl'):.3f} | avg length {avg('words'):.1f} words")
    return out

# %% Baseline before training
before = evaluate("oncesi")

# %% Add LoRA adapters (0.49% of parameters are trainable)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=16, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=3407,
)
model.print_trainable_parameters()

# %% Train (loss only on the summary tokens)
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only

with open(f"{DATA_DIR}/train.jsonl", encoding="utf-8") as f:
    train_rows = [json.loads(s) for s in f]

def to_text(ex):
    # Build the prompt exactly as at inference time, then append the target summary + EOS
    prompt = tokenizer.apply_chat_template(ex["messages"][:2], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    return {"text": prompt + ex["messages"][2]["content"] + "<|im_end|>\n"}

ds = Dataset.from_list([to_text(e) for e in train_rows]).train_test_split(test_size=45, seed=42)

FastLanguageModel.for_training(model)
trainer = SFTTrainer(
    model=model, tokenizer=tokenizer,
    train_dataset=ds["train"], eval_dataset=ds["test"],
    args=SFTConfig(
        dataset_text_field="text",
        per_device_train_batch_size=2, gradient_accumulation_steps=4,  # effective batch 8
        num_train_epochs=2, learning_rate=2e-4, warmup_steps=5,
        lr_scheduler_type="linear", optim="adamw_8bit", weight_decay=0.01,
        logging_steps=5, eval_strategy="steps", eval_steps=20, per_device_eval_batch_size=2,
        seed=3407, output_dir="outputs_qwen35", report_to="none",
    ),
)
trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                  response_part="<|im_start|>assistant\n")
trainer.train()

# %% Save adapter + loss curve
import matplotlib.pyplot as plt
model.save_pretrained(f"{DATA_DIR}/lora_adapter"); tokenizer.save_pretrained(f"{DATA_DIR}/lora_adapter")
h = trainer.state.log_history
tr = [(x["step"], x["loss"]) for x in h if "loss" in x]
ev = [(x["step"], x["eval_loss"]) for x in h if "eval_loss" in x]
plt.figure(figsize=(7, 4))
plt.plot(*zip(*tr), label="Training loss"); plt.plot(*zip(*ev), "o-", label="Validation loss")
plt.axvline(51, ls="--", c="gray"); plt.xlabel("Step"); plt.ylabel("Loss"); plt.legend()
plt.title("Qwen3.5-2B LoRA – Turkish economy news summarization")
plt.savefig(f"{DATA_DIR}/loss.png", dpi=150, bbox_inches="tight")

# %% After training, plus a fair baseline (adapter off, same EOS/generation config)
after = evaluate("sonrasi")
with model.disable_adapter():
    before_fair = evaluate("oncesi_adil")

# %% Merge LoRA into the base weights for GGUF conversion on the Mac
model.save_pretrained_merged(f"{DATA_DIR}/merged_16bit", tokenizer, save_method="merged_16bit")
