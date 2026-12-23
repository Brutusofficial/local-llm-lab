"""
Build the Turkish economy-news summarization dataset (450 train / 50 test).

Source: nihalzk/HTV-News on Hugging Face (173,179 Turkish news articles with
title, summary, full text and URL). The dataset card asks for research use only,
so this repo ships the script, not the data.

This is the same logic that was run in Google Colab for the project.
Usage:  python scripts/prepare_data.py        -> data/train.jsonl, data/test.jsonl
"""
import json, os
import pandas as pd
from huggingface_hub import hf_hub_download

OUT_DIR = "data"
SYSTEM = ("Sen bir ekonomi haberi editörüsün. Verilen haberi 1-2 cümlelik, "
          "tarafsız ve bilgi odaklı bir özetle anlat. Haberde olmayan bilgi ekleme.")


def tr_lower(s: pd.Series) -> pd.Series:
    # Python's lower() mishandles Turkish dotted/dotless I
    return s.str.replace("İ", "i").str.replace("I", "ı").str.lower()


# 1) Download
path = hf_hub_download("nihalzk/HTV-News", "htv_news.xlsx", repo_type="dataset")
df = pd.read_excel(path)  # columns: Başlık, Özet, İçerik, Link
print("All articles:", len(df))

# 2) Keep economy news by title keywords (the site has no category field;
#    almost every URL sits under /gundem/)
keywords = [
    r"enflasyon", r"\bfaiz", r"\bdolar", r"\beuro\b", r"merkez bankas",
    r"\bborsa", r"\bbist\b", r"tüik", r"asgari ücret", r"gram altın",
    r"altın fiyat", r"\bekonomi", r"\bvergi", r"ihracat", r"ithalat",
    r"cari açık", r"işsizlik", r"\bkredi", r"\bbanka", r"\bpiyasa",
    r"akaryakıt", r"\bbenzin", r"\bmotorin", r"doğal ?gaz", r"\bzam\b", r"\bzamm",
]
eco = df[tr_lower(df["Başlık"].fillna("")).str.contains("|".join(keywords), regex=True)].copy()
eco = eco.dropna(subset=["İçerik", "Özet"])
eco["content_words"] = eco["İçerik"].str.split().str.len()
eco["summary_words"] = eco["Özet"].str.split().str.len()
print("Economy keyword match:", len(eco))

# 3) Drop crime/celebrity noise caught by words like "dolar" or "banka"
noise = r"soy|gözaltı|tutuklan|cinayet|dolandır|soruşturma|arda turan"
eco = eco[~tr_lower(eco["Başlık"]).str.contains(noise, regex=True)]
print("After noise filter:", len(eco))

# 4) Remove duplicate articles (also prevents train/test leakage)
eco = eco.drop_duplicates(subset=["Başlık"])
print("After de-duplication:", len(eco))

# 5) Length filter
eco = eco[eco["content_words"].between(80, 500) & eco["summary_words"].between(10, 50)]
print("After length filter:", len(eco))

# 6) Drop "summaries" that are just a copy of the article's opening
eco["is_copy"] = eco.apply(lambda r: r["Özet"].strip()[:60] in r["İçerik"], axis=1)
print("Share of copied summaries:", round(eco["is_copy"].mean(), 2))
eco = eco[~eco["is_copy"]]
print("After removing copies:", len(eco))

# 7) Sample 500 and split
eco = eco.sample(n=min(500, len(eco)), random_state=42)
test, train = eco.iloc[:50], eco.iloc[50:]


def to_chat(r):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Haberi özetle:\n\n" + r["İçerik"].strip()},
        {"role": "assistant", "content": r["Özet"].strip()},
    ]}


os.makedirs(OUT_DIR, exist_ok=True)
for name, part in [("train", train), ("test", test)]:
    with open(f"{OUT_DIR}/{name}.jsonl", "w", encoding="utf-8") as f:
        for _, r in part.iterrows():
            f.write(json.dumps(to_chat(r), ensure_ascii=False) + "\n")
print(f"Saved {len(train)} train / {len(test)} test examples to {OUT_DIR}/")
