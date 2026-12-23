import json, re, time, requests
from collections import Counter

def tok(t):
    t = t.replace("İ", "i").replace("I", "ı").lower()
    return re.findall(r"\w+", t)

def f1(ortak, n_hyp, n_ref):
    if ortak == 0: return 0.0
    p, r = ortak / n_hyp, ortak / n_ref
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

import os
TEST = "data/test.jsonl" if os.path.exists("data/test.jsonl") else "results/finetune/test.jsonl"
with open(TEST, encoding="utf-8") as f:
    test = [json.loads(s) for s in f]

sonuc, t0 = [], time.time()
for o in test:
    r = requests.post("http://localhost:8080/v1/chat/completions", json={
        "messages": o["messages"][:2], "temperature": 0, "max_tokens": 150})
    hyp = r.json()["choices"][0]["message"]["content"].strip()
    ref = o["messages"][2]["content"]
    R, H = tok(ref), tok(hyp)
    sonuc.append({"ref": ref, "hyp": hyp, "r1": rouge_n(R, H, 1),
                  "r2": rouge_n(R, H, 2), "rl": rouge_l(R, H), "kelime": len(H)})

ort = lambda k: sum(s[k] for s in sonuc) / len(sonuc)
print(f"[Mac, Q4_K_M] ROUGE-1: {ort('r1'):.3f} | ROUGE-2: {ort('r2'):.3f} | "
      f"ROUGE-L: {ort('rl'):.3f} | Ort. uzunluk: {ort('kelime'):.1f} kelime | "
      f"Süre: {time.time()-t0:.0f} sn")

with open("results/finetune/sonrasi_q4_mac.jsonl", "w", encoding="utf-8") as f:
    for s in sonuc: f.write(json.dumps(s, ensure_ascii=False) + "\n")

for s in sonuc[:2]:
    print("\nGERÇEK:", s["ref"], "\nMODEL :", s["hyp"])

